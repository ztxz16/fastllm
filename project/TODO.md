# 项目待办

状态整理日期：2026-11-28；实现梳理参照 `9849a51f`，各次服务器验收的具体 Git 提交待补充。先看下方状态表，点击编号定位详情，再展开原始需求、验收条件与证据。
**实现、验证、验收分开判断：有代码、有脚本、局部 PASS，均不等于整项验收成功。**

跨会话继续测试先读 [PD 测试交接记录](PD_TEST_HANDOFF.md)。其中保存部署快照、命令归档与接续方法；当前状态仍以本文件主表为准。

**2026-11-27 用户确认：本次 C++/CUDA 版本的编译与加载、protocol 41/41、Router 20/20、GPU IPC 24/24 均已通过。**
后续用户回传非 PD 基线 1/1，以及 TP1→TP1、Graph/Prefix 关闭的 pull、push 生成对照各 15/15 exact PASS。
同配置的 push、pull 取消与资源释放用例也分别回传 7/7 PASS、退出码 0。
随后 TP1→TP1、Graph 开启 / Prefix 关闭的 pull、push 也分别回传 15/15 exact PASS，D/对照服务实际 Graph 回放核查均通过，总退出码均为 0。
本次 TP1→TP1、Graph/Prefix 均开启的 pull、push 分别回传 15/15 exact PASS；D/对照 Graph 回放、P/对照前缀复用核查均通过，总退出码均为 0。
随后 Graph 关闭 / Prefix 开启的 pull、push 分别回传 15/15 exact PASS；实际 Eager 执行、P/对照前缀复用核查均通过，总退出码均为 0。
随后 GPU 1、3 的非 PD TP2 离线基线回传 15/15 PASS；两个 rank 的 NCCL 调用各增加 3864 次，录制与总退出码均为 0，已生成完整基线文件；该项不代表 TP2→TP2 PD exact 通过。
随后 P=[0,2]、D=[1,3] 的 TP2→TP2 pull 回传 15/15 exact PASS；P 两个 rank 的 NCCL 调用各增加 504 次，D 各增加 3864 次；D 完成 1008 个传输批次、1290338304 字节，生成与总退出码均为 0。
同部署的 TP2→TP2 push 随后回传 15/15 exact PASS；P 两个 rank 的 NCCL 调用各增加 504 次，D 各增加 3864 次；P 本轮完成 1008 个传输批次、1290338304 字节，生成与总退出码均为 0。
随后 GPU 1、3 的非 PD TP2 Graph 基线录制通过；两个 rank 的 Graph 捕获各增加 20 次、回放各增加 140 次、NCCL 调用各增加 4344 次，录制与总退出码均为 0，已保存对应离线基线；该项不代表同配置 PD exact 通过。
随后同四卡部署的 TP2→TP2 pull、D Graph 开启 / Prefix 关闭回传 15/15 exact PASS；P 两个 rank 的 NCCL 各增加 504 次，D 各增加 4368 次，D 各 rank 的 Graph 捕获增加 21 次、回放增加 161 次；D 本轮拉取 1008 批、1290338304 字节，生成与总退出码均为 0。
同配置 TP2→TP2 push 随后回传 15/15 exact PASS；P 两个 rank 的 NCCL 各增加 504 次，D 各增加 4368 次；D 各 rank 的 Graph 捕获增加 21 次（累计各 42 次）、回放增加 161 次；P 本轮推送 1008 批、1290338304 字节，生成与总退出码均为 0。
随后 GPU 1、3 的非 PD TP2、Graph/Prefix 均开启基线录制回传 15/15 PASS；两个 rank 各增加 Graph 捕获 20 次、回放 140 次、NCCL 调用 4344 次、前缀命中 9 次及复用 3456 Token。基线完整性检查通过，录制与总退出码均为 0；该项不代表同配置 PD exact 通过。
随后 P/D 均开启 Prefix、P Eager / D Graph 的 TP2→TP2 pull 回传 15/15 exact PASS；P 各 rank 的 NCCL 增加 504 次、原生前缀命中增加 2 次、复用增加 512 Token，另记录本轮请求 local_reused=2944；D 各 rank 的 NCCL 增加 4368 次、Graph 捕获增加 21 次、回放增加 161 次。D 本轮拉取 1008 批、1290338304 字节，生成及总退出码均为 0。
同配置 TP2→TP2 push 随后回传 15/15 exact PASS；P 各 rank 的 NCCL 增加 504 次、原生前缀命中增加 2 次、复用增加 768 Token，另记录本轮请求 local_reused=3328；D 各 rank 的 NCCL 增加 4368 次、Graph 捕获增加 21 次（累计各 42 次）、回放增加 161 次。P 本轮推送 1008 批、1290338304 字节，生成及总退出码均为 0。
随后 GPU 1、3 的非 PD TP2、Graph 关闭 / Prefix 开启基线录制回传 15/15 PASS；两个 rank 各增加 Eager Decode 140 次、NCCL 调用 3864 次、前缀命中 9 次及复用 3456 Token，Graph 捕获/回放增量均为 0。基线完整性与 P 保持不变核查通过，录制及总退出码均为 0；该项不代表同配置 PD exact 通过。
随后 TP2→TP2、Graph 关闭 / 双端 Prefix 开启的 pull 回传 15/15 exact PASS；P 各 rank 的 NCCL 增加 504 次、前缀命中增加 2 次、原生复用增加 512 Token，服务级本轮新请求 local_reused=1664；D 各 rank 的 Eager Decode 增加 161 次、NCCL 增加 3864 次。两端 Graph 捕获/回放增量均为 0，D 本轮拉取 1008 批、1290338304 字节，生成及总退出码均为 0。
同配置 TP2→TP2 push 随后回传 15/15 exact PASS；P 各 rank 的 NCCL 增加 504 次、前缀命中增加 2 次、原生复用增加 768 Token，服务级本轮新请求 local_reused=3584；D 各 rank 的 Eager Decode 增加 161 次、NCCL 增加 3864 次。两端 Graph 捕获/回放增量均为 0，P 本轮推送 1008 批、1290338304 字节，生成及总退出码均为 0。
以上各自约定范围均标记“验收成功”，直接列在 [PD 分离状态表](#pd-分离) 最前面；依据为用户服务器结果，本地未代跑。
当前重点：**原计划第 6 步的普通 TP1→TP1 基础矩阵已完成：Graph 关闭/开启 × Prefix 关闭/开启 × pull/push 共 8 种组合，各 15/15 exact PASS（PD-V06/V07/V10/V11/V12/V13/V14/V15）。第 7 步：非 PD TP2 离线基线（PD-V16）及 P=[0,2]、D=[1,3]、Graph/Prefix 关闭的 TP2→TP2 pull（PD-V17）、push（PD-V18）均已通过。Graph 开启 / Prefix 关闭的非 PD TP2 基线（PD-V19）及 D Graph 开启的 TP2→TP2 pull（PD-V20）、push（PD-V21）也已通过；Graph/Prefix 均开启的非 PD TP2 基线（PD-V22）及 P/D 均开启 Prefix、P Eager / D Graph 的 TP2→TP2 pull（PD-V23）、push（PD-V24）均已通过；TP2 Eager/Prefix 非 PD 基线（PD-V25）及对应 pull（PD-V26）、push（PD-V27）均已通过。至此当前 TP2→TP2 部署的 D Graph 开关 × 双端 Prefix 开关 × pull/push 共 8 种配置各 15/15 exact PASS，P 保持 Eager；普通 DP2×TP1 的 load、Graph/Prefix 关闭配置下 pull（PD-V29）与 push（PD-V31）均已通过；普通 DP2 Graph 基线（PD-V32）及 P Eager / D Graph、Prefix 关闭的 pull（PD-V33）与 push（PD-V34）均已通过；普通 DP2 Graph/Prefix 均开启的非 PD 基线（PD-V35）及双端 Prefix 开启、P Eager / D Graph 的 pull（PD-V36）、push（PD-V37）均已由用户确认全部 PASS。普通 DP2 Eager/Prefix 非 PD 基线（PD-V38）及对应 pull（PD-V39）、push（PD-V40）均已由用户确认全部 PASS；至此当前普通 DP2×TP1、load 部署的 D Graph 开关 × 双端 Prefix 开关 × pull/push 共 8 种配置全部通过，P 保持 Eager、回传关闭。Attention DP2/EP2→Attention DP2/EP2 的 load、Eager、Prefix 关闭 pull（PD-V45）与 push（PD-V46）均已通过；对应 D Graph 开启 / Prefix 关闭的 pull（PD-V48）与 push（PD-V49）也均已通过；Graph+Prefix 非 PD 基线（PD-V50）及双端 Prefix 开启的 pull（PD-V51）、push（PD-V52）均已通过，Eager/Prefix 非 PD 基线（PD-V53）也已通过，双端 Eager/Prefix pull（PD-V54）与 push（PD-V55）均已通过；至此 Attention DP2/EP2、load、P Eager 的 D Graph 开关 × 双端 Prefix 开关 × pull/push 八种基础配置全部验收成功。普通 TP1→TP2、Eager/Prefix 关闭的 pull（PD-V56）随后通过：15/15 exact PASS，分片配对、D 双 rank 执行、释放及拉取核查通过。同配置 push（PD-V57）也已通过：15/15 exact PASS，P 推送、双目标 rank、配对、释放及模型服务不变核查通过。反向 TP2→TP1 pull（PD-V58）修正设备分配后续验通过：15/15 exact PASS，双源 rank、分片合并、Eager、释放及 D 拉取核查通过；使用在线同配置普通 TP1 对照。同配置反向 push（PD-V59）随后通过：15/15 exact PASS，双源 rank、分片合并、Eager、释放及 P 推送核查通过。普通 TP1→TP2 与 TP2→TP1、Eager/Prefix 关闭的 pull/push 四种组合均已验收成功；混合部署 P Attention DP2/EP2 → D 普通 TP1、Eager/Prefix 关闭的 pull（PD-V60）随后通过：15/15 exact PASS，双源副本、连续到分页 KV、完成释放及 D 拉取核查通过；同配置 push（PD-V61）随后通过：15/15 exact PASS，双源副本、连续到分页 KV、完成释放、P 推送及模型服务不变核查通过。普通 TP1 → Attention DP2/EP2 pull（PD-V62）原报告 13/15 exact PASS、2 FAIL；2026-11-28 改为三级接受后，两条原生贪心对照已由 Top5 接受（PD-E02），历史运行核查已由用户回传 6/6 PASS、退出码 0（PD-E03），正式请求候选证据仍待补齐。同配置 push（PD-V63）已完成：独立运行核查 6/6 PASS、退出码 0（PD-E06），生成 13/15 exact PASS、两项缺候选证据，生成及总退出码 1；不再以贪心数值或逐层定位作为接受前置，其他配置、规模与策略继续单列待验。第 8 步 Graph/Prefix 关闭的 TP1→TP1 push、pull 各 7/7 已通过；普通 TP1→Attention DP2/EP2、Eager/Prefix 关闭的 pull/push 也已由用户回传各 7/7 PASS，子组及总退出码均为 0（PD-V64/V65）；新机普通 TP1→TP2、Eager/Prefix/回传关闭的 pull/push 随后各 7/7 PASS，运行与清理核查通过，总报告 8/8 PASS（PD-V72/V73）；反向 TP2→TP1 随后也各 7/7 PASS、子组退出码 0、总报告 8/8 PASS（PD-V74/V75），至此本机 TP1↔TP2 四组合共 28 项基础生命周期通过；随后普通 TP1→DP2×TP1、load 的 pull/push 各 11/11 PASS、子组退出码 0、总报告 8/8 PASS（PD-V76/V77），4 个配对/断连场景均覆盖 D 副本 0/1，非目标副本不变、KV 全归还。反向普通 DP2×TP1→TP1 的 pull/push 随后各 11/11 PASS、子组退出码 0、总报告 8/8 PASS（PD-V78/V79），双源副本实际 Prefill、隔离与释放核查通过。随后 Attention DP2/EP2→普通 TP1 的 pull/push 各 11/11 PASS、子组退出码 0、总报告 8/8 PASS（PD-V80/V81），双源实际 Prefill、共享 EP 组身份、请求释放及正常卸载检查通过。本机 V72～V81 十组合累计 94 项生命周期通过；随后 V82/V83 D Graph 各 11/11 生命周期及运行核查通过，共同收尾首次缺 D 正常卸载证据；最小入口修正后的 E09 已由用户回传 4/4 PASS，实际 Graph、正常卸载与进程清理通过，约定范围完成，历史 FAIL 原样保留。本机 V72～V83 十二组合累计 116 项生命周期通过；随后 V84/V85 普通 TP1→TP1、P Eager/D Graph 的 pull/push 各 7/7 PASS、子组退出码 0，总编排 8/8 PASS，Graph 实际执行、释放与正常卸载通过。随后 V86/V87 普通 TP1→TP2、P Eager/D Graph 的 pull/push 也各 7/7 PASS、子组退出码 0，总编排 8/8 PASS；双 rank Graph/NCCL、分片、传输方向及正常卸载检查通过。随后 V88/V89 反向 TP2→TP1、P Eager/D Graph 的 pull/push 也各 7/7 PASS、子组退出码 0，总编排 8/8 PASS；P 双 rank NCCL、源分片、D Graph、释放及正常卸载检查通过。随后 V90/V91 普通 TP1→DP2×TP1、load、P Eager/D Graph 的 pull/push 各 11/11 PASS、子组退出码 0、总编排 8/8 PASS；双目标副本覆盖、隔离、Graph 执行、释放及正常卸载检查通过，10 个进程无强杀或残留。随后 V92/V93 普通 DP2×TP1→TP1、load、P Eager/D Graph 的 pull/push 各 11/11 PASS、子组退出码 0、总编排 8/8 PASS；双源副本覆盖、实际 Prefill、隔离、D Graph、释放及正常卸载检查通过，10 个进程无强杀或残留。随后 V94/V95 普通 TP1→Attention DP2/EP2、load、P Eager/D Graph 的 pull/push 各 11/11 PASS、子组退出码 0、总编排 8/8 PASS；双目标副本覆盖、分页到连续 KV、共享 EP 组 Graph 复用及请求释放通过，正常卸载时 D 固定 KV/Graph 归零，9 个进程无强杀或残留。本机 V72～V95 二十四组合累计 224 项生命周期通过，E09 四项独立另计；此前列明的 108 项 Graph 扩展批次已全部完成，剩余 0 项，用户随后明确回传 V98/V99 普通 TP1→TP1、双端 Eager、P Prefix 开启/D Prefix 关闭的总报告 PASS 及 PD 验证 PASS，按既定 pull/push 各 9 项范围验收成功；该次未提供目录、逐项表、退出码及原始 runtime/shutdown。用户随后单独确认 V96/V97 P Prefix、D Graph 生命周期 PASS，按两方向各 9 项与共同收尾范围验收成功；已知原运行目录，未回传逐项表或原始运行日志。本机 V72～V99 二十八组合累计 260 项生命周期通过，V96～V99 四组合共 36 项均已完成；用户随后单独确认 V100 普通 TP1→TP2、P Prefix 开启/D Graph 的 pull 生命周期 PASS，按既定 9 项及运行/清理范围验收成功，本机 V72～V100 二十九组合累计 269 项。用户随后明确确认 V101 同配置 push 生命周期 PASS，按既定 9 项及运行/清理范围验收成功；V100/V101 两方向共 18 项完成，本机 V72～V101 三十组合累计 278 项。用户随后明确确认 V102 同拓扑 P Prefix/D Eager pull 生命周期 PASS，按既定 9 项及运行/清理范围验收成功；本机 V72～V102 三十一组合累计 287 项。用户随后明确确认 V103 同配置 push 生命周期 PASS，按既定 9 项及运行/清理范围验收成功；V102/V103 两方向共 18 项完成，本机 V72～V103 三十二组合累计 296 项。用户随后明确确认 V104 反向 TP2→TP1 P Prefix/D Graph pull 生命周期 PASS，按既定 9 项及运行/清理范围验收成功；本机 V72～V104 三十三组合累计 305 项。用户随后明确确认 V105 同配置 push 生命周期 PASS，按既定 9 项及运行/清理范围验收成功；V104/V105 两方向共 18 项完成，本机 V72～V105 三十四组合累计 314 项，完成不重跑；V106 双端 Eager pull 首次启动检查因 Address already in use 失败，原报告及退出码 1 保留；只读排障后用户明确回传续验总报告 PASS，按既定 9 项生命周期及运行/清理范围验收成功，本机 V72～V106 三十五组合累计 323 项，完成不重跑；用户随后明确确认 V107 同配置 push 生命周期 PASS，按既定 9 项及运行/清理范围验收成功；V106/V107 两方向共 18 项完成，本机 V72～V107 三十六组合累计 332 项，完成不重跑；V108 TP1→DP2×TP1 P Prefix/D Graph pull 首次启动检查因端口冲突失败、退出码 1，原失败保留；带监听/TCP 证据和端口等待的新目录续验随后由用户明确确认总报告 PASS，按既定 15 项生命周期及运行/清理范围验收成功，本机 V72～V108 三十七组合累计 347 项，完成不重跑；用户随后明确确认 V109 同配置 push 生命周期 PASS，按既定 15 项及运行/清理范围验收成功；V108/V109 两方向共 30 项完成，本机 V72～V109 三十八组合累计 362 项，已交付的本批用例完成不重跑；其他 Prefix 配置、并发/在途取消和真实超时等范围仍待展开。其他配置、并发/在途取消、超时、回传、压力、故障及性能仍待验。Attention DP/EP 前缀缓存一致性仍失败。**
第 7 步的普通 DP2×TP1 非 PD 离线基线（PD-V28）已由用户回传通过：正式 `load` 调度、Graph/Prefix 关闭，15/15 录制用例 PASS，GPU 1、3 的两个副本各增加 70 次 Eager Decode，基线完整性与 P 保持不变核查通过，录制及总退出码均为 0。该项不代表 DP 的 PD exact 或负载策略全量验收。
第 7 步普通 DP 的配对缺口已补入正式 C++ 路径：按实际分片传输边筛选候选，再选副本并绑定本次交接；调度预留不提前分配 D 的 KV。用户服务器已完成新核心构建；35 个配对控制用例（PD-V30）补齐测试输入后复验 35/35 PASS、退出码 0，首次缺字段失败保留为历史。随后 P=[0,2]、D=[1,3] 的 DP2×TP1→DP2×TP1、load、pull、Graph/Prefix/回传关闭（PD-V29）回传 15/15 exact PASS；两端各副本承接请求数均为 [11,10]，D 的 Eager Decode 增量为 [81,80]，D 本轮拉取 504 批、1290338304 字节；配对与实际执行核查通过，生成与总退出码均为 0。本机仅 0↔1、2↔3 支持 P2P，本次核查确认请求只走对应可达配对。
配对修复后的既有回归已由用户回传：protocol 41/41、Router 20/20 全部 PASS，两项退出码均为 0（PD-V02/PD-V03）。上述控制回归与 PD-V29 的真实模型 pull 分别记录验收。同配置普通 DP push（PD-V31）随后由用户回传 15/15 exact PASS；修正核查脚本的角色条件后，对原始快照离线复核 PASS、退出码 0：双方请求分配均为 [10,11]，各 21 次交接均完成并释放，D 的 Eager Decode 增量为 [80,81]，P 推送 504 批、1290338304 字节。原始脚本误报的 FAIL 保留。普通 DP2×TP1、Graph 开启 / Prefix 关闭的非 PD 基线（PD-V32）随后由用户回传 15/15 录制 PASS；两个副本各新增捕获 10 次、回放 70 次，基线完整性与 P 保持不变核查通过，录制及总退出码均为 0。随后普通 DP2、P Eager / D Graph、Prefix 关闭的 pull（PD-V33）由用户回传 15/15 exact PASS；两端请求分配均为 [11,10]，D 捕获增量 [11,10]、回放增量 [81,80]，P 捕获/回放增量均为 0，D 拉取 504 批、1290338304 字节，生成及总退出码均为 0。同配置 push（PD-V34）随后回传 15/15 exact PASS；两端请求分配均为 [10,11]，D 捕获增量 [10,11]、回放增量 [80,81]，P 捕获/回放增量均为 0，P 推送 504 批、1290338304 字节；配对、完成释放及实际执行核查通过，生成及总退出码均为 0。普通 DP2 Graph+Prefix 非 PD 基线（PD-V35）随后由用户明确确认“已经全部pass”，按约定的录制与运行核查范围验收；详细运行目录与计数尚未回传。随后用户明确确认 PD-V36“全部pass”，按双端 Prefix 开启、P Eager / D Graph 的普通 DP2 pull 约定范围验收：15 个 exact 用例及双副本前缀复用、Graph、配对、完成释放和实际拉取核查；详细运行目录与计数尚未回传。同配置 push（PD-V37）随后由用户明确确认“全部pass了”，按约定的 15 个 exact 用例及双副本前缀复用、D Graph、配对、完成释放、P 端实际推送与服务保持不变核查验收；详细运行目录与计数尚未回传。普通 DP2×TP1、Graph 关闭 / Prefix 开启的非 PD 基线（PD-V38）随后由用户明确确认“全部pass”，按约定的 15 个录制用例及双副本 Eager/前缀复用、Graph 关闭、基线完整性和 P/Router 不变核查验收；详细运行目录与计数尚未回传。随后同配置普通 DP pull（PD-V39）由用户明确确认“全部pass”，按约定的 15 个 exact 用例及双副本前缀复用、D Eager、Graph 关闭、配对、完成释放、D 端实际拉取和 P/Router 不变核查验收；详细运行目录与计数尚未回传。同配置普通 DP push（PD-V40）随后由用户明确确认“全部pass”，按约定的 15 个 exact 用例及双副本前缀复用、D Eager、两端 Graph 关闭、配对、完成释放、P 端实际推送与服务保持不变核查验收；详细运行目录与计数尚未回传。当前普通 DP2×TP1、load 的基础八种配置全部通过；异构 TP、Attention DP/EP、其他规模与策略、回传及压力/性能继续保留待验。
迁移前的 PASS 与构建失败记录保留为历史证据；当前基础验证和生成验收状态以本次 C++/CUDA 版本确认结果为准。
GGUF 的两项兼容补丁已随 `986b9685` 回退；表格不再将它们列为当前已实现。
2026-11-27 曾尝试按上游提交替换两个 GGUF 文件，因不构成完整依赖版本升级已撤销；
随后按用户确认，完整同步 FastLLM 上游 `e33b3cb7` 的 GGUF 组件（全部 7 个文件），
在第三方目录外新增版本清单与完整性校验，并保留 FT 自有 CPU 算子的三处指令集条件修正。
当前完整版本与静态检查已接入，服务器构建、GGUF 及模型回归仍待验收；此前四项 PASS 不覆盖本次升级。

状态口径：

- **实现**：未实现 / 部分实现 / 已接入 / 已实现 / 已回退 / 待核对。已接入只说明已有路径，完整要求仍待验证。
- **验证**：待验证 / 待复验 / 部分通过 / 未通过 / 已通过 / 待核对。待核对表示证据不足，不能据此断言没有运行。
- **验收**：未验收 / 部分验收 / 未通过 / 验收成功。部分验收表示列明的范围已通过、整项仍有剩余验证；该条目全部约定范围通过后标记“验收成功”。
- 表格括号内注明适用范围；旧版、局部或模拟结果不能替代当前版本的真实模型/GPU 验收。
- 更新事项时在主表维护当前状态，详情保存验收范围、证据与历史，不另建当前状态入口；历史报告、FAIL 与原始证据不改写。

**当前问题（2026-11-28 规则更新后）**：原 PD-V62 为 13/15 exact PASS；原生完整生成的两条贪心对照已按用户新规则在 Top5 级接受，exact 差异保留为 WARNING，见 PD-E02。历史运行核查已通过（PD-E03），正式 PD 请求及基线的候选证据仍待补齐，重点为原采样用例；跨后端 RNG 不同不能用来直接接受原采样差异。同配置 push（PD-V63）也已完成，运行核查 6/6 PASS（PD-E06）、生成 13/15 exact PASS；采样第 4 个和并发 4 第 7 个 Token 分歧，缺候选仍未通过。两方向分歧位置相同不等于逐请求输出已证实一致。用户随后要求第 7 步先暂停；离线对照、候选补证与扩展矩阵暂不执行，4 个生成 case 保持待验。保留全部历史报告，详见 [PD-V62](#pd-v62) 与 [PD-V63](#pd-v63)。

## 状态总览

### PD 分离

**当前执行安排（2026-11-29 用户换机）**：环境与拓扑采集已回传（PD-E07）：4×V100，GPU0/1/2 相互 P2P 读写 OK，GPU3 与其余卡均 TNS，无 NVLink；默认 nvcc 13.0 不支持 SM70。工具链补查后，四个原生目标已由用户回传编译 PASS、退出码 0（PD-V66）；新产物位于本轮独立结果目录的 build 下。V67 新扩展加载与 V68 protocol 41/41 均已由用户回传 PASS，按各自范围验收成功；本轮使用 Python 标准库，无需先安装服务依赖。GPU0/1（PD-V69）、GPU0/2（PD-V70）与 GPU1/2（PD-V71）的真实 IPC 均已由用户回传各 24/24 全部通过，本轮三组共 72/72 PASS；V71 总退出码 0、stderr 为空，三组不重跑。用户已授权第 8 步在当前拓扑可验证的范围继续验证，硬件受限配置留待后续。PD-E08 依赖补齐并修正协调器检查后，用户已回传 10/10 PASS（新目录 20261129T031952Z_pd_e08_dependency_recheck_a5973ea1），部署前核查约定范围验收成功；本次未单独贴出退出码和 stderr，不声称已核对这两份文件。原 7 PASS/3 FAIL、退出码 1 的历史报告保留。普通 TP1→TP2、P=GPU0/D=GPU1/2 的第 8 步生命周期随后已由用户回传 pull/push 各 7/7 PASS（PD-V72/V73），8/8 编排核查全部 PASS，含模型就绪、双 rank 通信、传输方向、释放与进程清理。本组验收成功，不重跑；反向 P=GPU1/2 普通 TP2→D=GPU0 普通 TP1 的 PD-V74/V75 随后也由用户回传 pull/push 各 7/7 PASS、两个子组退出码 0，总报告 8/8 PASS，运行与清理核查通过。至此本机 Eager/Prefix/回传关闭的 TP1↔TP2 四种生命周期组合共 28 项约定范围验收成功；随后普通 TP1→普通 DP2×TP1、load 的 V76/V77 已由用户回传 pull/push 各 11/11 PASS、子组退出码 0、总报告 8/8 PASS，双目标副本覆盖、非目标副本状态不变、KV 全归还、传输方向和进程清理均通过；本机已完成上述六组合共 50 项生命周期。本轮总退出码文件未单独贴出，验收依据为用户完整 PASS 报告。反向 P=GPU1/2 普通 DP2×TP1→D=GPU0 普通 TP1 的 V78/V79 随后也由用户回传 pull/push 各 11/11 PASS、子组退出码 0、总报告 8/8 PASS：四个配对/断连场景覆盖两个 P 源副本，需计算场景实际 Prefill、未选中 P 不变、KV 全归还，传输方向与清理核查通过。本机 V72～V79 八组合累计 72 项生命周期按各自范围验收成功；本次总退出码文件未单独贴出。随后 PD-V80/V81：P=GPU1/2 Attention DP2/EP2→D=GPU0 普通 TP1 的 pull/push 已由用户回传各 11/11 PASS、子组退出码 0、总报告 8/8 PASS。四个配对/断连场景均覆盖双源副本，需计算场景实际 Prefill、共享 EP 组身份、请求释放、传输方向与正常卸载检查通过。本机 V72～V81 十组合累计 94 项生命周期按各自范围验收成功；本次总退出码文件和 shutdown 原文未单独贴出。PD-V82/V83 随后已回传：P Eager/D Graph、Prefix/回传关闭的 pull/push 各 11/11 PASS、子组退出码 0，双源覆盖、Graph 实际捕获/回放及请求释放通过；两个 runtime 均 PASS。总报告 7 PASS/1 FAIL，唯一失败为 process_cleanup 缺少唯一 D 正常卸载证据。用户随后回传总退出码 1、P/D 各 143、外层 cleanup forced/remaining 为空，D 原生日志为空、shutdown.json 为 0 个；与 SIGTERM→SystemExit→普通 TP 异常回收机制吻合。已在正式 PD Python 入口作最小修正：仅已排空的 SIGTERM 延后传播，先正常关闭模型上下文再保留 143；异常及未排空仍沿用原路径。第 8 步 PD-E09 首次补验已回传启动检查 FAIL：服务器合并 sk 后 Git 提交变化，旧命令仍要求与 E08 完全一致；cleanup 的 pids/forced/remaining 均为空，模型服务和请求未启动。随后按实际代码差异、已审查 sk 版本与修复摘要核查的新目录续验已由用户回传 4/4 PASS（20261129T054318Z_pd_e09_shutdown_retry_fa1d8d0b）：1 次 pull 生成 8 Token，D Graph 捕获 1/回放 8/Eager 0，D 正常卸载记录 PASS、KV/Graph 工作区归零，cleanup 无强杀或残留。E09 验收成功；V82/V83 以原 22 项及本次共同收尾补验组合收尾，原总 FAIL 和 22 项 PASS 均保留，不重跑。本机 V72～V83 十二组合累计 116 项生命周期通过，E09 的 4 项另计。随后 PD-V84/V85 已由用户回传 PASS（20261129T060055Z_pd_v84_v85_tp1_tp1_graph_lifecycle_a224a00c）：普通 TP1→TP1、P=GPU1 Eager/D=GPU0 Graph、Prefix/回传关闭，pull/push 各 7/7 PASS、两个子组退出码 0，总报告 8/8 PASS。两次断连各 Graph 捕获 1/回放 3/warmup 1/Eager 0、重试 0；请求与 KV/Graph 释放、运行方向及正常卸载检查通过，cleanup 的 8 个 PID 无强杀、无残留。随后 PD-V86/V87 已由用户回传 PASS（20261129T071003Z_pd_v86_v87_tp1_tp2_graph_lifecycle_c205a32b）：P=GPU0 TP1 Eager、D=GPU1/2 TP2 Graph，pull/push 各 7/7 PASS、子组退出码 0，总编排 8/8 PASS；断连各捕获 1/回放 3/Eager 0/重试 0，双 rank Graph/NCCL、分片、释放和正常卸载检查通过，cleanup 的 9 个 PID 无强杀或残留。本次总退出码、原始 runtime 和 shutdown 文件未单独贴出，按完整 PASS 报告与子组/清理证据验收。随后 PD-V88/V89 已由用户回传 PASS（20261129T072923Z_pd_v88_v89_tp2_tp1_graph_lifecycle_b5743ad7）：P=GPU1/2 TP2 Eager、D=GPU0 TP1 Graph，pull/push 各 7/7 PASS、子组退出码 0，总编排 8/8 PASS；断连各捕获 1/回放 3/Eager 0/重试 0，P 双 rank NCCL、分片、释放和正常卸载检查通过，cleanup 的 9 个 PID 无强杀或残留。本次总退出码、原始 runtime 和 shutdown 文件未单独贴出，按完整 PASS 报告与子组/清理证据验收。随后 PD-V90/V91 已由用户回传 PASS（20261129T074400Z_pd_v90_v91_tp1_dp2_graph_lifecycle_2a5a1a96）：P=GPU0 TP1 Eager、D=GPU1/2 两个独立 TP1 Graph 副本，load、Prefix/回传关闭；pull/push 各 11/11 PASS、子组退出码 0、总编排 8/8 PASS。四个配对/断连场景均覆盖 D 副本 0/1，非目标副本不变，四次断连各捕获 1/回放 3/warmup 1/Eager 0/重试 0；KV/Graph 释放、传输方向和正常卸载检查通过，cleanup 的 10 个 PID 无强杀或残留。本次总退出码、原始 runtime、shutdown 和服务退出码未单独贴出，按用户完整 PASS 报告与子组/清理证据验收。随后 PD-V92/V93 已由用户回传 PASS（20261129T081610Z_pd_v92_v93_dp2_tp1_graph_lifecycle_fec5f05c）：P=GPU1/2 普通 DP2×TP1 Eager、load，D=GPU0 TP1 Graph，Prefix/回传关闭；pull/push 各 11/11 PASS、子组退出码 0、总编排 8/8 PASS。四个配对/断连场景均覆盖 P 副本 0/1，双源实际 Prefill、未选中 P 不变、KV/Graph 释放通过；四次断连各捕获 1/回放 3/warmup 1/Eager 0/重试 0。传输方向和正常卸载检查通过，cleanup 的 10 个 PID 无强杀或残留；总退出码、原始 runtime、shutdown 和服务退出码未单独贴出，按用户完整 PASS 报告与子组/清理证据验收。随后 PD-V94/V95 已由用户回传 PASS（20261129T083834Z_pd_v94_v95_tp1_ep2_graph_lifecycle_29e26e97）：P=GPU0 TP1 Eager、D=GPU1/2 Attention DP2/EP2 Graph，load、Prefix/回传关闭；pull/push 各 11/11 PASS、子组退出码 0、总编排 8/8 PASS。四个配对/断连场景均覆盖 D 副本 0/1；每方向 P Prefill 6 次、双目标各 3 次。共享 EP 组 Graph 的 pull 捕获/回放增量为 1/6，push 为 0/6，Eager 增量均为 0；两方向各传输 96 批、3145728 字节，分别由 D 拉取、P 推送。请求占用与传输预算逐项归还，Attention 固定 KV/Graph 按模型保留并复用；已贴 D 正常卸载原文证明两个 rank 的请求、固定 KV/Graph 工作区及计数归零。cleanup 的 9 个 PID 无强杀或残留；本次总退出码、P shutdown 与服务退出码原文未单独贴出，依据用户完整 PASS 报告及已贴原始 runtime、D shutdown 验收，不编造未读原文。本机 V72～V95 累计 224 项生命周期通过，108 项 Graph 扩展批次已全部完成、剩余 0 项；用户随后明确回传第 8 步 PD-V98/V99 TP1→TP1 P Prefix/D Eager 生命周期总报告 PASS 及 PD 验证 PASS；按既定 P=GPU1、D=GPU0、双端 Eager、仅 P Prefix 开启、回传关闭、固定 257 Token 的 pull/push 各 9 项与共同收尾范围验收成功。该次仅有 PASS 标题，运行目录、逐项表、退出码及原始 runtime/shutdown 未提供，不编造计数或日志。用户随后单独回传 V96/V97 P Prefix 生命周期 PASS，按既定 P Eager/Prefix 开启、D Graph/Prefix 关闭、pull/push 各 9 项与共同收尾范围验收成功；原目录为 20261129T085628Z_pd_v96_v97_tp1_prefix_lifecycle_b0f2100c，本次未提供逐项表、退出码或原始 runtime/shutdown。本机 V72～V99 明确确认累计为 260 项，V96～V99 四组合共 36 项均已完成；用户随后明确回传 V100 TP1→TP2 P Prefix pull 生命周期 PASS，按既定 9 项及运行/正常卸载范围验收成功。本次仅有 PASS 标题，未提供目录、逐项表、退出码及原始运行日志；用户随后明确回传 V101 同配置 push 生命周期 PASS，按既定 9 项及运行/正常卸载范围验收成功；该次也仅有 PASS 标题，未提供目录、逐项表、退出码及原始运行日志。用户随后明确回传 V102 TP1→TP2 P Prefix/D Eager pull 生命周期 PASS，按既定 9 项及运行/正常卸载范围验收成功；该次仅有 PASS 标题，未提供目录、逐项表、退出码及原始运行日志。用户随后明确回传 V103 同配置 push 生命周期 PASS，按既定 9 项及运行/正常卸载范围验收成功；该次也仅有 PASS 标题，未提供目录、逐项表、退出码及原始运行日志。用户随后明确回传 V104 反向 TP2→TP1 P Prefix pull 生命周期 PASS，按既定 P=GPU1/2 TP2 Eager/Prefix 开启、D=GPU0 TP1 Graph/Prefix 关闭、回传关闭的 9 项及运行/正常卸载范围验收成功；该次仅有 PASS 标题，未提供目录、逐项表、退出码及原始运行日志。用户随后明确回传 V105 同配置 push 生命周期 PASS，按既定 9 项及运行/正常卸载范围验收成功；该次也仅有 PASS 标题，未提供目录、逐项表、退出码及原始运行日志。本机 V72～V105 累计 314 项，E09 四项独立另计，完成不重跑。V106 已由用户回传启动检查失败（20261129T101857Z_pd_v106_tp2_tp1_prefix_eager_pull_fd5f6dc6）：preflight 为 OSError: [Errno 98] Address already in use，process_cleanup PASS，编排报告 2/5，未启动本轮模型服务或执行 9 项生命周期，pull 子报告不存在。随后用户回传只读诊断（20261129T103132Z_pd_v106_port_diag_9c504e17）：原退出码 1，traceback 确认 E08 idle 的普通 bind 失败；原监听快照没有四个测试端口、GPU jobs 为空，cleanup 三项列表为空；当前四端口监听/TCP 状态与 GPU 查询均退出 0 且为空，V105/V106 测试及监护 PID 已不存在或不可读。无法追认当时具体端口或 TIME_WAIT；随后提供原 runner 不变、后台最多等待端口 120 秒后重新完整检查的新目录续验命令。用户随后明确回传“第8步 PD-V106 TP2→TP1 P Prefix/D Eager pull 生命周期: PASS”，按既定 9 项及运行/清理范围验收成功，本机 V72～V106 累计 323 项；本次仅有 PASS 标题，未回传续验目录、逐项表、退出码及原始 runtime/shutdown，不编造原文，原启动失败及退出码 1 保留。用户随后执行 V107 旧启动命令，因选中 V106 原失败目录而在来源核查阶段退出，尚未创建本次 V107 运行目录或启动测试；随后交付限定读取 V106 续验目录并保留报告、退出码、运行/清理及摘要检查的完整更正命令。用户随后明确回传“第8步 PD-V107 TP2→TP1 P Prefix/D Eager push 生命周期: PASS”，按既定 9 项及运行/清理范围验收成功，本机 V72～V107 累计 332 项，E09 独立另计；本次仅有 PASS 标题，未回传运行目录、逐项表、退出码或原始 runtime/shutdown，不编造原文。V106/V107 两方向共 18 项完成，原失败及来源选择错误历史保留，完成不重跑。V108 随后回传失败目录 20261129T105945Z_pd_v108_tp1_dp2_prefix_pull_c7718fdd、总退出码 1：preflight 为 Address already in use，process_cleanup PASS，仅完成 2/5 项编排，15 项生命周期未执行。核对发现此前已交付的 V108/V109 旧启动命令未同步 V106/V107 后补的端口等待；仍立即执行四端口普通 bind 检查，具体占用端口及状态尚未取得。已准备保留原 V108 runner 的新目录续验：后台记录具体端口及 TCP 原始状态，有监听则停止启动，无监听但不可绑定则限时等待，之后仍做完整 preflight；原失败不覆盖。用户随后明确回传“第8步 PD-V108 TP1→DP2×TP1 P Prefix pull 生命周期: PASS”，按既定 15 项及运行/清理范围验收成功，本机 V72～V108 累计 347 项，E09 独立另计；本次仅有 PASS 标题，未回传续验目录、逐项表、退出码或原始运行日志，不编造原文，原失败及退出码 1 保留。V109 更正命令改为读取 V108 retry 并复用相同启动保护；此前执行旧命令选中原失败目录的来源核查退出历史保留。用户随后明确回传“第8步 PD-V109 TP1→DP2×TP1 P Prefix push 生命周期: PASS”，按既定 15 项及运行/清理范围验收成功，本机 V72～V109 累计 362 项，E09 独立另计；本次仅有 PASS 标题，未回传运行目录、逐项表、退出码或原始日志，不编造原文。V108/V109 两方向共 30 项完成，本批已交付用例全部通过，不扩大为第 8 步整体完成；其他 Prefix 配置、并发/在途取消、真实超时仍待展开。E09 回传未单独贴出总退出码、P 卸载及 P/D 退出码原文，按完整 PASS 报告及已贴证据记录，不编造原文。GPU3 不参与跨卡 PD 传输。旧服务器的 UUID、PID、服务快照及 build 缓存不能直接用于新机部署；旧验收与原始证据保留。第 7 步继续暂停，V62/V63 合计 4 个生成 case 待验；2026-11-28 第 8 步 PD-V64/V65 各 7/7 PASS 的约定范围已完成，不重复提交旧命令。新机编译、PD 扩展加载、protocol、GPU0/1/2 三组 IPC 及 TP1↔TP2 基础生命周期约定范围已通过；Attention 反向 Eager 生命周期也已通过；其他执行配置、并发/在途取消与真实超时仍待验。

**PD-V01～PD-V40 的各自约定范围已验收成功；PD-V31 的原始核查脚本 FAIL 保留，PD-V32/V35/V38 仅为非 PD 基线验收，PD-V35～V40 来源为用户明确确认全部 PASS。** PD- 编号行是功能事项；已有通过范围的标记“部分验收”，剩余范围列在“下一步”。
2026-11-28 服务器重装后，四个原生目标重新编译成功（PD-V41）；随后用户确认 protocol 41 个用例全部 PASS（PD-V42），原生扩展已能执行该组检查，具体加载路径与摘要待报告归档。用户回传新环境四卡两两 NV2、P2P 读写全部 OK，旧机器跨组不可达限制不再适用于新环境；环境检查时无服务监听。Attention 副本证据修正的 9 个回归用例已由用户回传全部 PASS、退出码 0（PD-V43）。Attention DP2/EP2、load、Eager、Prefix 关闭的非 PD 基线随后通过：15 个录制用例全部 PASS，双 rank 的 Eager Decode 各增加 70，归档完整，生成与总退出码均为 0（PD-V44）。同配置 Attention DP2/EP2→Attention DP2/EP2 的 pull 对照随后通过（PD-V45）：15/15 exact PASS，两端副本请求数均为 [11,10]，D 的 Eager Decode 增量为 [81,80]，D 拉取 504 批、1271660544 字节；配对、执行与释放核查通过，生成及总退出码均为 0。同配置 push 随后通过（PD-V46）：15/15 exact PASS，两端副本请求数均为 [10,11]，P 的 Eager Decode 增量为 [0,0]、D 为 [80,81]，P 推送 504 批、1271660544 字节；配对、执行与释放核查通过，生成及总退出码均为 0。Attention DP2/EP2、Graph 开启 / Prefix 关闭的非 PD 基线已通过（PD-V47）：15/15 录制 PASS，双 rank 各捕获 +1、回放 +140，归档完整且 P 不变。同配置 pull / D Graph 对照也已通过（PD-V48）：15/15 exact PASS，D 双 rank 捕获各 +1、回放各 +160，两端副本请求数均为 [11,10]，D 拉取 504 批、1271660544 字节，生成及总退出码均为 0；原端口编排失败证据保留。同配置 push / D Graph 对照随后通过（PD-V49）：15/15 exact PASS，两端副本请求数均为 [10,11]；D 双 rank 各复用已有 1 次捕获，新增捕获均为 0、回放各 +161、Eager Decode 增量均为 0；P 推送 504 批、1271660544 字节，生成及总退出码均为 0。Attention DP2/EP2 Graph+Prefix 非 PD 基线（PD-V50）随后通过：15/15 录制 PASS，两个 rank 各捕获 +1、回放 +140、Eager Decode +0，前缀命中增加 [9,7]、复用 Token 增加 [2190,1674]；归档完整、P/PD Router 不变，生成及总退出码均为 0；本项不代表 PD exact 已通过。同配置双端 Prefix 开启的 pull（PD-V51）随后通过：15/15 exact PASS，两端副本请求数均为 [11,10]，P 原生前缀命中增量 [9,6]、复用 Token 增量 [2190,1163]，另列请求级 local_reused [2045,1023]；D 双 rank 捕获各 +1、回放各 +161，D 拉取 504 批、1271660544 字节，生成及总退出码均为 0。此前验收保留为 2026-11-27 环境的结论，不要求因此重跑全部矩阵；当前 Attention DP2/EP2、load、Prefix 关闭的 D Graph 开关 × pull/push 共四种配置已通过，双端 Prefix 开启 / D Graph 的 pull 也已通过；同配置 push（PD-V52）随后通过：15/15 exact PASS，P/D 请求数均为 [10,11]；P 前缀命中增量 [7,8]、原生复用 Token 增量 [2182,2199]、请求级 local_reused 各 1534；D 各复用 1 次已有捕获、回放各 +161，P 推送 504 批、1271660544 字节，生成与总退出码 0、模型服务保持不变。至此 Attention 基础矩阵六种 PD 配置通过。随后 Eager/Prefix 非 PD 基线（PD-V53）回传 15/15 录制 PASS：双 rank 的 Eager Decode 各 +70、捕获/回放增量均 0，前缀命中增加 [9,7]、复用 Token 增加 [2190,1674]；归档完整、P/PD Router 不变，生成及总退出码均 0。随后双端 Eager/Prefix pull（PD-V54）回传 15/15 exact PASS：两端请求数均 [11,10]；P 前缀命中增加 [9,7]、原生复用 Token 增加 [2710,2182]，请求级 local_reused [2045,1534]；D Eager Decode 增量 [81,80]，两端捕获/回放增量 0，D 拉取 504 批、1271660544 字节，P 不重启，生成与总退出码 0。随后同配置 push（PD-V55）由用户回传 15/15 exact PASS：两端请求数均 [10,11]；P 前缀命中增加 [8,8]、原生复用 Token 增加 [2704,2199]，请求级 local_reused [2045,1534]；D Eager Decode 增量 [80,81]，两端捕获/回放增量 0，P 推送 504 批、1271660544 字节，模型服务保持不变，生成与总退出码 0。当前 Attention 基础矩阵 8/8 配置验收成功；普通 TP1→TP2、Eager/Prefix 关闭的 pull（PD-V56）续验随后通过：15/15 exact PASS，双端各 21 次请求，D 两个 rank 的 Eager Decode 各 +161、NCCL 各 +3864，D 拉取 1008 批、1290338304 字节，生成及总退出码均为 0。同配置 push（PD-V57）随后由用户回传 15/15 exact PASS：双端各 21 次请求，P rank 0 的 NCCL +504、Eager Decode +0，D 双 rank 的 NCCL 各 +3864、Eager Decode 各 +161，P 推送 1008 批、1290338304 字节；配对、释放及模型服务不变核查通过，生成与总退出码均 0。反向 TP2→TP1 pull（PD-V58）随后由用户回传续验成功：15/15 exact PASS；P 双 rank 的 NCCL 各 +504，D 的 Eager Decode +161、完整 TP1 对照 +140；三端各 21 次请求，D 拉取 1008 批、1290338304 字节，配对、释放、在线对照配置一致及 Router 不变核查通过，生成与总退出码均为 0。原 GPU 分配错误导致的启动失败保留为历史。同配置反向 push（PD-V59）随后由用户回传 15/15 exact PASS：P 双 rank 的 NCCL 各 +504、Eager Decode 各 +0；D Eager Decode +161、完整 TP1 对照 +140；三端各 21 次请求，P 推送 1008 批、1290338304 字节，配对、合并、释放、在线对照配置一致及模型服务不变核查通过，生成与总退出码均为 0。至此普通 TP1→TP2 与 TP2→TP1、Eager/Prefix 关闭的 pull/push 共四种组合全部验收成功；普通模式与 Attention DP/EP 混合部署及其他配置、规模与策略仍单独待验。
“验证状态”的通过结论只适用于括号中列明的检查或用例。
**测试步骤号沿用[原 13 步计划](../docs/pd_disaggregation/TESTING.md#测试步骤编号)**：第 6 步为生成正确性，第 7 步为并行模式组合，第 8 步为取消与资源释放。`PD-Vxx` 是验收对象编号，不是步骤号；PD-V06/V07、PD-V10/V11、PD-V12/V13 和 PD-V14/V15 对应第 6 步的不同配置，PD-V08/V09 对应第 8 步的两个组合。提前执行第 8 步不代表第 6、7 步的其余范围已经完成。

**执行说明要求（2026-11-29 用户明确）**：后续每次执行测试或给出服务器命令前，先说明“原计划第几步、步骤名称、本轮子项与范围”，并列明对应 PD-V 编号（如已分配）。换机后的基础复验也沿用原步骤号；换机后的真实 GPU IPC 复验属于第 4 步，不能因包含传输取消/释放用例而称为第 8 步。

| 编号 | 事项 | 实现状态 | 验证状态 | 验收状态 | 下一步 |
| --- | --- | --- | --- | --- | --- |
| [PD-E07](#pd-e07) | 2026-11-29 新服务器环境、任务与拓扑核查 | 已完成（Python 后台采集，用户服务器回传） | 已通过（仅信息采集；各查询退出码 0，GPU 空闲且 PD 端口未监听；默认 CUDA 13.0 与 SM70 不兼容，Python 依赖缺失已识别） | 验收成功 | 本次快照完成；CUDA 12.6 工具链已确认，GPU0/1/2 三组实际 IPC 已通过 V69～V71；模型运行另验 |
| [PD-E08](#pd-e08) | 第 8 步启动准备：部署前核查 | 已完成（依赖补齐、按产物职责修正检查；用户服务器执行） | 已通过（2026-11-29 用户回传新报告 10/10 PASS，目录及元信息齐；退出码文件未单独贴出） | 验收成功 | 本范围完成，不重跑；启动新机 TP1→TP2 服务后继续第 8 步生命周期，原 FAIL 保留 |
| [PD-E09](#pd-e09) | 第 8 步 V82/V83 收尾：SIGTERM 排空后正常卸载补验 | 已修正（Python PD 入口；已推送 sk） | 已通过（2026-11-29 用户回传续验 4/4 PASS；8 Token，D Graph 捕获 1/回放 8/Eager 0，正常卸载及进程清理通过） | 验收成功 | 本项完成，不重跑；原 Git 检查 FAIL 保留，总退出码与 P 卸载原文本次未单独贴出；其余配置另验 |
| [PD-E10](#pd-e10) | 第 8 步主动断连后的 HTTP 错误日志处理 | 未修改 | 待验证（V82/V83 四条断连后出现 InterruptedError→BrokenPipe 日志；资源释放用例已 PASS） | 未验收 | 单独讨论预期断连的日志处理，本轮不扩大修正范围；不将日志噪声当作 Graph 计算失败 |
| [PD-V66](#pd-v66) | 第 1 步新服务器：四个原生目标编译（2026-11-29） | 复用既有 C++/CUDA 目标 | 已通过（用户回传四目标编译及产物存在性 PASS，阶段 artifacts，退出码 0） | 验收成功 | 构建已结束，不重跑；新产物加载、protocol 及三组 IPC 已通过 V67～V71；模型执行器运行另验 |
| [PD-V67](#pd-v67) | 第 1 步新服务器：V66 原生 PD 扩展加载 | 复用正式 C++ 扩展与 Python 加载入口 | 已通过（2026-11-29 用户回传 native_load PASS；新扩展路径、摘要、ABI 与 CUDA12 Runtime 已核对） | 验收成功 | 本项完成，不重跑；运行目录与退出码文件待归档，不扩展为模型执行器或 GPU 验收 |
| [PD-V68](#pd-v68) | 第 2 步新服务器：protocol 41 个控制与映射用例 | 复用既有正式 C++ 测试入口；Python 标准库编排 | 已通过（2026-11-29 用户回传总汇总 PASS、protocol 41/41 PASS 及全部用例表） | 验收成功 | 本项完成，不重跑；运行目录与退出码文件待归档，继续新机模型服务准备 |
| [PD-V69](#pd-v69) | 第 4 步新服务器：GPU0/1 真实 IPC 24 个用例 | 复用正式 C++ 传输后端与既有 IPC 测试；Python 后台编排 | 已通过（2026-11-29 用户回传总报告 PASS、24/24 全部 PASS） | 验收成功 | 本组完成，不重跑；运行目录与退出码文件待归档；三组卡对均已完成，模型运行另验 |
| [PD-V70](#pd-v70) | 第 4 步新服务器：GPU0/2 真实 IPC 24 个用例 | 复用既有 C++/CUDA 后端与 IPC 测试 | 已通过（2026-11-29 用户回传总报告 PASS、24/24 全部 PASS） | 验收成功 | 本组完成，不重跑；运行目录与退出码文件待归档；三组卡对均已完成，模型运行另验 |
| [PD-V71](#pd-v71) | 第 4 步新服务器：GPU1/2 真实 IPC 24 个用例 | 复用既有 C++/CUDA 后端与 IPC 测试 | 已通过（2026-11-29 用户回传 24/24 PASS，总退出码 0，stderr 为空） | 验收成功 | 本轮三组卡对全部完成，不重跑；准备新机模型服务，再继续第 8 步未覆盖配置 |
| [PD-V72](#pd-v72) | 第 8 步取消与资源释放：普通 TP1→TP2、pull、Eager/Prefix/回传关闭 | 已接入（正式 C++/CUDA 生命周期；Python 编排与核查） | 已通过（2026-11-29 用户回传 pull 7/7 PASS；模型就绪、双 rank 通信、D 拉取及释放核查通过） | 验收成功 | 本组合完成，不重跑；反向 TP2→TP1 已通过 V74/V75，TP1↔DP2×TP1 两方向已通过 V76～V79 |
| [PD-V73](#pd-v73) | 第 8 步取消与资源释放：普通 TP1→TP2、push、Eager/Prefix/回传关闭 | 已接入（正式 C++/CUDA 生命周期；Python 编排与核查） | 已通过（2026-11-29 用户回传 push 7/7 PASS；P 推送、双 rank 通信、释放及本轮进程清理通过，总报告 8/8 PASS） | 验收成功 | 本组合完成，不重跑；反向 TP2→TP1 已通过 V74/V75；此轮退出码文件未单独贴出 |
| [PD-V74](#pd-v74) | 第 8 步取消与资源释放：普通 TP2→TP1、pull、Eager/Prefix/回传关闭 | 已接入（正式 C++/CUDA 生命周期；Python 编排与核查） | 已通过（2026-11-29 用户回传 pull 7/7 PASS、子组退出码 0；P 双 rank NCCL、D 单 rank Eager、D 拉取与释放核查通过） | 验收成功 | 本组合完成，不重跑；与 V75 共用总报告 8/8 PASS，TP1→DP2×TP1 多副本生命周期已通过 V76/V77 |
| [PD-V75](#pd-v75) | 第 8 步取消与资源释放：普通 TP2→TP1、push、Eager/Prefix/回传关闭 | 已接入（正式 C++/CUDA 生命周期；Python 编排与核查） | 已通过（2026-11-29 用户回传 push 7/7 PASS、子组退出码 0；P 推送、双源 rank/单目标 rank 执行、释放及进程清理通过，总报告 8/8 PASS） | 验收成功 | 本组合完成，不重跑；TP1↔TP2 基础四组合共 28 项通过，其他第 8 步范围继续独立待验 |
| [PD-V76](#pd-v76) | 第 8 步取消与资源释放：普通 TP1→DP2×TP1、load、pull、Eager/Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；4 个配对/断连场景均覆盖 D 副本 0/1，非目标副本不变、KV 全归还、D 拉取核查通过） | 验收成功 | 本组合完成，不重跑；反向普通 DP2×TP1→TP1 已通过 V78/V79 |
| [PD-V77](#pd-v77) | 第 8 步取消与资源释放：普通 TP1→DP2×TP1、load、push、Eager/Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；双副本覆盖、非目标副本不变、KV 全归还、P 推送及进程清理通过，总报告 8/8 PASS） | 验收成功 | 与 V76 共 22 项生命周期通过；并发/在途取消、超时等另验，总退出码文件本次未单独贴出 |
| [PD-V78](#pd-v78) | 第 8 步取消与资源释放：普通 DP2×TP1→TP1、load、pull、Eager/Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；四场景覆盖 P 副本 0/1，需计算场景实际 Prefill、未选中 P 不变、KV 全归还和 D 拉取核查通过） | 验收成功 | 本组合完成，不重跑；Attention DP2/EP2→普通 TP1 随后已通过 V80/V81 |
| [PD-V79](#pd-v79) | 第 8 步取消与资源释放：普通 DP2×TP1→TP1、load、push、Eager/Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；双源副本、实际 Prefill、P 推送、KV 释放和进程清理通过，总报告 8/8 PASS） | 验收成功 | 与 V78 共 22 项通过；本机 V72～V79 八组合累计 72 项生命周期通过，其余范围独立待验 |
| [PD-V80](#pd-v80) | 第 8 步取消与资源释放：Attention DP2/EP2→普通 TP1、load、pull、Eager/Prefix/回传关闭 | 已接入（C++/CUDA 正式路径；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；四场景覆盖 P 副本 0/1，实际 Prefill、共享 EP 组身份、请求释放及 D 拉取核查通过） | 验收成功 | 本组合完成，不重跑；D Graph 的 V82/V83 已结合 E09 正常停机补验收尾 |
| [PD-V81](#pd-v81) | 第 8 步取消与资源释放：Attention DP2/EP2→普通 TP1、load、push、Eager/Prefix/回传关闭 | 已接入（C++/CUDA 正式路径；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；P 推送、双源 Prefill、请求释放、EP 正常卸载及本轮进程清理通过，总报告 8/8 PASS） | 验收成功 | 与 V80 共 22 项通过，本机 V72～V81 累计 94 项；总退出码文件与 shutdown 原文本次未单独贴出 |
| [PD-V82](#pd-v82) | 第 8 步取消与资源释放：Attention DP2/EP2→普通 TP1、load、pull、P Eager/D Graph、Prefix/回传关闭 | 已接入（C++/CUDA 正式路径；Python 入口停机修正） | 已通过（原 11/11 生命周期、子组退出码 0、runtime PASS；2026-11-29 E09 同拓扑共同收尾补验 4/4 PASS） | 验收成功 | 原用例与独立正常卸载补验组合收尾；原总 FAIL/退出码 1 保留，未重跑整组；其他配置及并发/在途取消另验 |
| [PD-V83](#pd-v83) | 第 8 步取消与资源释放：Attention DP2/EP2→普通 TP1、load、push、P Eager/D Graph、Prefix/回传关闭 | 已接入（C++/CUDA 正式路径；Python 入口停机修正） | 已通过（原 11/11 生命周期、子组退出码 0、runtime PASS；2026-11-29 E09 同拓扑共同收尾补验 4/4 PASS） | 验收成功 | 原用例与独立正常卸载补验组合收尾；原总 FAIL/退出码 1 保留，未重跑整组；其他配置及并发/在途取消另验 |
| [PD-V84](#pd-v84) | 第 8 步取消与资源释放：普通 TP1→TP1、pull、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 入口与测试编排） | 已通过（2026-11-29 用户回传 7/7 PASS、子组退出码 0；断连 Graph 捕获 1/回放 3/Eager 0，D 拉取/P 未推送、请求释放通过） | 验收成功 | 本组合完成，不重跑；两方向共 14 项、总编排 8/8 PASS；后续 TP1→TP2 D Graph 已由 V86/V87 验收成功 |
| [PD-V85](#pd-v85) | 第 8 步取消与资源释放：普通 TP1→TP1、push、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 入口与测试编排） | 已通过（2026-11-29 用户回传 7/7 PASS、子组退出码 0；断连 Graph 捕获 1/回放 3/Eager 0，P 推送/D 未拉取、正常卸载及进程清理通过） | 验收成功 | 本组合完成，不重跑；两方向共 14 项、总编排 8/8 PASS；后续 TP1→TP2 D Graph 已由 V86/V87 验收成功 |
| [PD-V86](#pd-v86) | 第 8 步取消与资源释放：普通 TP1→TP2、pull、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 7/7 PASS、子组退出码 0；双 rank Graph/NCCL、分片、D 拉取及释放检查通过；断连捕获 1/回放 3/Eager 0） | 验收成功 | 本组合完成，不重跑；P=GPU0、D=GPU1/2；两方向共 14 项、总编排 8/8 PASS，原始 runtime 统计本次未单独贴出 |
| [PD-V87](#pd-v87) | 第 8 步取消与资源释放：普通 TP1→TP2、push、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 7/7 PASS、子组退出码 0；P 推送、双 rank Graph/NCCL、KV 释放及正常卸载检查通过；9 个进程无强杀/残留） | 验收成功 | 本组总编排 8/8 PASS，完成后不重跑；反向 TP2→TP1 D Graph 已由 V88/V89 验收成功；总退出码及 shutdown 原文未单独贴出 |
| [PD-V88](#pd-v88) | 第 8 步取消与资源释放：普通 TP2→TP1、pull、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 7/7 PASS、子组退出码 0；P 双 rank NCCL、源分片、D 拉取及释放检查通过；断连 Graph 捕获 1/回放 3/Eager 0） | 验收成功 | P=GPU1/2、D=GPU0，本组合完成，不重跑；两方向共 14 项、总编排 8/8 PASS；runtime 原始统计未单独贴出 |
| [PD-V89](#pd-v89) | 第 8 步取消与资源释放：普通 TP2→TP1、push、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 7/7 PASS、子组退出码 0；P 推送、双源 rank 释放、D Graph 与正常卸载检查通过；9 个进程无强杀/残留） | 验收成功 | 与 V88 同组，共 14 项生命周期；总退出码及 shutdown 原文未单独贴出；后续进度见 V90/V91 与 PD-28 |
| [PD-V90](#pd-v90) | 第 8 步取消与资源释放：普通 TP1→DP2×TP1、load、pull、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；四个配对/断连场景覆盖 D 副本 0/1，隔离、Graph、释放及 D 拉取检查通过） | 验收成功 | P=GPU0，D=GPU1/2 两个独立 TP1 副本；同组总编排 8/8 PASS，实际 Graph、正常卸载及清理通过；依据用户回传报告登记 |
| [PD-V91](#pd-v91) | 第 8 步取消与资源释放：普通 TP1→DP2×TP1、load、push、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；P 推送、双目标副本 Graph/隔离/释放及正常卸载检查通过；10 个进程无强杀/残留） | 验收成功 | 与 V90 同组，共 22 项生命周期；总退出码及 shutdown 原文未单独贴出；后续进度见 V92/V93 与 PD-28 |
| [PD-V92](#pd-v92) | 第 8 步取消与资源释放：普通 DP2×TP1→TP1、load、pull、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；四个配对/断连场景覆盖 P 副本 0/1，实际 Prefill/隔离、D Graph/释放及 D 拉取检查通过） | 验收成功 | P=GPU1/2 两个独立 TP1 副本，D=GPU0；同组总编排 8/8 PASS；依据用户回传报告登记，本组合完成不重跑 |
| [PD-V93](#pd-v93) | 第 8 步取消与资源释放：普通 DP2×TP1→TP1、load、push、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；P 推送、双源副本覆盖/隔离、D Graph/释放及正常卸载检查通过；10 个进程无强杀/残留） | 验收成功 | 与 V92 同组共 22 项生命周期；总退出码及 shutdown 原文未单独贴出；后续进度见 V94/V95 与 PD-28 |
| [PD-V94](#pd-v94) | 第 8 步取消与资源释放：普通 TP1→Attention DP2/EP2、load、pull、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；双目标覆盖、分页到连续 KV、D 拉取、共享 EP 组 Graph 执行/复用及请求释放通过） | 验收成功 | P=GPU0，D=GPU1/2；共享组 Graph 捕获 +1/回放 +6/Eager +0；同组编排 8/8 PASS，正常卸载见 V95；按用户服务器报告登记，完成不重跑 |
| [PD-V95](#pd-v95) | 第 8 步取消与资源释放：普通 TP1→Attention DP2/EP2、load、push、P Eager/D Graph、Prefix/回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户回传 11/11 PASS、子组退出码 0；P 推送、双目标覆盖、共享 Graph 复用及正常卸载通过；9 个进程无强杀/残留） | 验收成功 | Graph 捕获 +0/回放 +6/Eager +0；D 两 rank 固定 KV/Graph 正常卸载归零；本机 V72～V95 累计 224 项生命周期，108 项 Graph 扩展批次全部完成；第 8 步其他场景仍待验 |
| [PD-V96](#pd-v96) | 第 8 步取消与资源释放：普通 TP1→TP1、pull、P Eager/Prefix 开启、D Graph/Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户单独确认 V96/V97 总报告 PASS；按既定 pull 9 项与共同收尾范围登记） | 验收成功 | 原目录 20261129T085628Z_pd_v96_v97_tp1_prefix_lifecycle_b0f2100c；依据为用户确认，未回传逐项表、退出码及原始 runtime/shutdown，不编造实测值；完成不重跑 |
| [PD-V97](#pd-v97) | 第 8 步取消与资源释放：普通 TP1→TP1、push、P Eager/Prefix 开启、D Graph/Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确确认同组 PASS；按既定 push 9 项与共同收尾范围登记） | 验收成功 | 与 V96 共 18 项；加上 V98/V99 的 D Eager 两方向 18 项，本机 V72～V99 累计 260 项；依据为用户确认而非代理实跑，完成不重跑 |
| [PD-V98](#pd-v98) | 第 8 步取消与资源释放：普通 TP1→TP1、pull、双端 Eager、P Prefix 开启/D Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传 V98/V99 总报告 PASS 及 PD 验证 PASS；按既定每方向 9 项的范围确认） | 验收成功 | P=GPU1、D=GPU0，固定 257 Token；缓存命中、取消后保留复用、Eager/传输/释放及正常卸载；本次目录、逐项表、退出码及 runtime/shutdown 原文未提供 |
| [PD-V99](#pd-v99) | 第 8 步取消与资源释放：普通 TP1→TP1、push、双端 Eager、P Prefix 开启/D Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确确认同组 PASS；按既定 push 9 项与共同收尾范围登记） | 验收成功 | 与 V98 共 18 项；V96/V97 随后也由用户单独确认，本机 V72～V99 累计 260 项；依据为用户确认而非代理实跑，完成不重跑 |
| [PD-V100](#pd-v100) | 第 8 步取消与资源释放：普通 TP1→TP2、pull、P Eager/Prefix 开启、D Graph 开启/Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传本项总报告 PASS；按既定 9 项生命周期与运行/清理范围登记） | 验收成功 | P=GPU0、D=GPU1/2；本机 V72～V100 累计 269 项，E09 独立另计；未回传目录、逐项表、退出码及原始运行日志；完成不重跑；V101～V105 已确认通过，V106 续验已确认通过；V107 也已确认通过；V108 续验已确认通过；V109 也已确认通过，本批完成 |
| [PD-V101](#pd-v101) | 第 8 步取消与资源释放：普通 TP1→TP2、push、P Eager/Prefix 开启、D Graph 开启/Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传本项总报告 PASS；按既定 9 项生命周期与运行/清理范围登记） | 验收成功 | P=GPU0、D=GPU1/2；V100/V101 两方向共 18 项完成，本机 V72～V101 累计 278 项，E09 独立另计；未回传目录、逐项表、退出码及原始运行日志；完成不重跑；V102～V105 已确认通过，V106 续验已确认通过；V107 也已确认通过；V108 续验已确认通过；V109 也已确认通过，本批完成 |
| [PD-V102](#pd-v102) | 第 8 步取消与资源释放：普通 TP1→TP2、pull、双端 Eager、P Prefix 开启/D Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传本项总报告 PASS；按既定 9 项生命周期与运行/清理范围登记） | 验收成功 | P=GPU0、D=GPU1/2；本机 V72～V102 累计 287 项，E09 独立另计；未回传目录、逐项表、退出码及原始运行日志；完成不重跑；V103～V105 已确认通过，V106 续验已确认通过；V107 也已确认通过；V108 续验已确认通过；V109 也已确认通过，本批完成 |
| [PD-V103](#pd-v103) | 第 8 步取消与资源释放：普通 TP1→TP2、push、双端 Eager、P Prefix 开启/D Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传本项总报告 PASS；按既定 9 项生命周期与运行/清理范围登记） | 验收成功 | P=GPU0、D=GPU1/2；V102/V103 两方向共 18 项完成，本机 V72～V103 累计 296 项，E09 独立另计；未回传目录、逐项表、退出码及原始运行日志；完成不重跑；V104/V105 已确认通过，V106 续验已确认通过；V107 也已确认通过；V108 续验已确认通过；V109 也已确认通过，本批完成 |
| [PD-V104](#pd-v104) | 第 8 步取消与资源释放：普通 TP2→TP1、pull、P Eager/Prefix 开启、D Graph 开启/Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传本项总报告 PASS；按既定 9 项生命周期与运行/清理范围登记） | 验收成功 | P=GPU1/2、D=GPU0；本机 V72～V104 累计 305 项，E09 独立另计；未回传目录、逐项表、退出码及原始运行日志；完成不重跑；V105 已确认通过，V106 续验已确认通过；V107 也已确认通过；V108 续验已确认通过；V109 也已确认通过，本批完成 |
| [PD-V105](#pd-v105) | 第 8 步取消与资源释放：普通 TP2→TP1、push、P Eager/Prefix 开启、D Graph 开启/Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传本项总报告 PASS；按既定 9 项生命周期与运行/清理范围登记） | 验收成功 | P=GPU1/2、D=GPU0；V104/V105 两方向共 18 项完成，本机 V72～V105 累计 314 项，E09 独立另计；随后只读诊断补充目录 20261129T101449Z_pd_v105_tp2_tp1_prefix_push_1dc25fa0、退出码 0；逐项表与原始运行日志未贴出；完成不重跑，V106 续验已确认通过，V107 也已确认通过；V108 续验已确认通过；V109 也已确认通过，本批完成 |
| [PD-V106](#pd-v106) | 第 8 步取消与资源释放：普通 TP2→TP1、pull、双端 Eager、P Prefix 开启/D Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传续验总报告 PASS；按既定 9 项生命周期与运行/清理范围登记） | 验收成功 | P=GPU1/2、D=GPU0；本机 V72～V106 累计 323 项，E09 独立另计；原启动失败及退出码 1 保留；本次未贴续验目录、逐项表、退出码或原始运行日志；完成不重跑；V107 更正来源后也已由用户确认通过，两方向共 18 项完成；V108 续验已确认通过；V109 也已确认通过，本批完成 |
| [PD-V107](#pd-v107) | 第 8 步取消与资源释放：普通 TP2→TP1、push、双端 Eager、P Prefix 开启/D Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传本项总报告 PASS；按既定 9 项生命周期与运行/清理范围登记） | 验收成功 | P=GPU1/2、D=GPU0；V106/V107 两方向共 18 项完成，本机 V72～V107 累计 332 项，E09 独立另计；本次未贴运行目录、逐项表、退出码及原始运行日志；原来源核查退出记录保留，完成不重跑；V108 续验已确认通过；V109 也已确认通过，本批完成 |
| [PD-V108](#pd-v108) | 第 8 步取消与资源释放：普通 TP1→DP2×TP1、load、pull、P Eager/Prefix 开启、D Graph/Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传续验总报告 PASS；按既定 15 项生命周期与运行/清理范围登记） | 验收成功 | P=GPU0、D=GPU1/2 两个独立 TP1 副本；本机 V72～V108 累计 347 项，E09 独立另计；原端口启动失败及退出码 1 保留；本次未贴续验目录、逐项表、退出码及原始运行日志；完成不重跑；V109 同配置 push 也已由用户确认通过，两方向共 30 项完成 |
| [PD-V109](#pd-v109) | 第 8 步取消与资源释放：普通 TP1→DP2×TP1、load、push、P Eager/Prefix 开启、D Graph/Prefix 关闭、回传关闭 | 已接入（正式 C++/CUDA；Python 测试编排） | 已通过（2026-11-29 用户明确回传本项总报告 PASS；按既定 15 项生命周期与运行/清理范围登记） | 验收成功 | P=GPU0、D=GPU1/2 两个独立 TP1 副本；V108/V109 两方向共 30 项完成，本机 V72～V109 累计 362 项，E09 独立另计；本次未贴运行目录、逐项表、退出码及原始运行日志；来源核查退出历史保留，完成不重跑；本批完成，第 8 步其他范围仍待验 |
| [PD-V41](#pd-v41) | 第 1 步新环境：四个原生目标编译（2026-11-28） | 已实现（C++/CUDA；Python 扩展绑定） | 已通过（用户回传四个目标编译完成及产物列表） | 验收成功 | 新环境 protocol 已通过（PD-V42）、拓扑已核对；模型运行另验 |
| [PD-V42](#pd-v42) | 第 2 步新环境：协议与逻辑映射（protocol，2026-11-28） | 已实现（C++ 核心；Python 测试） | 已通过（用户明确确认 41 个用例全部 PASS；详细报告未回传） | 验收成功 | 拓扑已核对；继续第 7 步 Attention DP/EP 基线，证据修正另列 PD-V43 |
| [PD-V43](#pd-v43) | 第 7 步准备：Attention 副本证据与基线配置回归 | 已修正（C++ 输出副本/组证据；Python 基线适配及 9 个控制用例） | 已通过（用户回传 9/9 PASS、退出码 0；错误 rank/device 拒绝且原生命令提交数为 0，归档区分 TP 与 EP 规模） | 验收成功 | 对应非 PD 基线已通过（PD-V44）；继续真实 PD 模型与传输验证 |
| [PD-V44](#pd-v44) | 第 7 步准备：Attention DP2/EP2 非 PD 离线基线，load、Eager、Prefix 关闭 | 已接入（C++ 调度与 EP 协调、CUDA 模型计算；Python 启动、录制与证据核查） | 已通过（2026-11-28 用户回传 15/15 录制 PASS；双 rank Eager Decode 各增加 70，归档完整，生成及总退出码 0） | 验收成功 | 本基线已用于 PD-V45 pull 与 PD-V46 push 对照；Graph 开启另录同配置基线，基线录制与 PD exact 分别验收 |
| [PD-V45](#pd-v45) | 第 7 步并行组合：Attention DP2/EP2→Attention DP2/EP2、load、pull、Graph/Prefix 关闭 | 已接入（C++ 调度/EP 协调与交接，CUDA 模型/IPC；Python 后台编排及核查命令） | 已通过（2026-11-28 用户回传 15/15 exact PASS；双副本、配对、Eager、释放及 D 拉取增量核查通过；生成及总退出码 0） | 验收成功 | 本组合及同配置 push（PD-V46）均完成；其余配置、回传及性能另验 |
| [PD-V46](#pd-v46) | 第 7 步并行组合：Attention DP2/EP2→Attention DP2/EP2、load、push、Graph/Prefix 关闭 | 已接入（C++ 调度/EP 协调与交接，CUDA 模型/IPC；Python 后台编排及证据核查） | 已通过（2026-11-28 用户回传 15/15 exact PASS；双副本、配对、Eager、释放及 P 推送增量核查通过；生成及总退出码 0） | 验收成功 | 本组合及 Graph 非 PD 基线（PD-V47）完成；继续对应 Graph pull/push 对照 |
| [PD-V47](#pd-v47) | 第 7 步准备：Attention DP2/EP2 非 PD 离线基线，load、Graph 开启、Prefix 关闭 | 已接入（C++ 调度/EP 协调、CUDA Graph 模型计算；Python 后台录制与证据核查命令） | 已通过（2026-11-28 用户回传 15/15 录制 PASS；双 rank 各捕获 +1、回放 +140，归档完整、P 不变；生成及总退出码 0） | 验收成功 | 已用于 PD-V48 pull 与 PD-V49 push 对照；Router 旧登记根治仍见 PD-34 |
| [PD-V48](#pd-v48) | 第 7 步并行组合：Attention DP2/EP2→Attention DP2/EP2、load、pull、D Graph 开启、Prefix 关闭 | 已接入（C++ 调度/EP 协调与交接，CUDA 模型/Graph/IPC；Python 后台编排与证据核查命令） | 已通过（2026-11-28 用户回传重试结果：15/15 exact PASS；双副本、配对、Graph、释放及 D 拉取增量核查通过；生成及总退出码 0） | 验收成功 | 原编排 FAIL 保留；同配置 push 已通过（PD-V49）；Prefix 开启及其他组合另验 |
| [PD-V49](#pd-v49) | 第 7 步并行组合：Attention DP2/EP2→Attention DP2/EP2、load、push、D Graph 开启、Prefix 关闭 | 已接入（C++ 调度/EP 协调与交接，CUDA 模型/Graph/IPC；Python 后台编排与证据核查命令） | 已通过（2026-11-28 用户回传 15/15 exact PASS；双副本、配对、Graph 复用/回放、释放及 P 推送增量核查通过；生成及总退出码 0） | 验收成功 | Prefix 关闭的 Eager/Graph × pull/push 四种配置均通过；Prefix 开启、其他并行组合、回传与性能另验 |
| [PD-V50](#pd-v50) | 第 7 步准备：Attention DP2/EP2 非 PD 离线基线，load、Graph/Prefix 均开启 | 已接入（C++ 调度/EP 协调，CUDA Graph 与前缀缓存；Python 后台编排及历史记录核查） | 已通过（2026-11-28 用户回传重试：15/15 录制 PASS；双 rank Graph/前缀复用、归档完整和 P/PD Router 不变核查通过，生成及总退出码 0） | 验收成功 | 首次编排 FAIL 保留；PD-V51 pull 与 PD-V52 push 已使用本基线通过；本基线不替代 PD exact 或既有前缀一致性验收 |
| [PD-V51](#pd-v51) | 第 7 步并行组合：Attention DP2/EP2→Attention DP2/EP2、load、pull、P Eager / D Graph、双端 Prefix 开启 | 已接入（C++ 调度/EP 协调与前缀复用，CUDA Graph/IPC；Python 后台编排与证据核查） | 已通过（2026-11-28 用户回传 15/15 exact PASS；双副本复用、D Graph、配对、释放及 D 拉取核查通过，生成及总退出码 0） | 验收成功 | 同配置 push 已单列 PD-V52 通过；本组合不关闭既有 Attention 前缀一致性问题 |
| [PD-V52](#pd-v52) | 第 7 步并行组合：Attention DP2/EP2→Attention DP2/EP2、load、push、P Eager / D Graph、双端 Prefix 开启 | 已接入（C++ 调度/EP 协调与前缀复用，CUDA Graph/IPC；Python 后台编排与证据核查） | 已通过（2026-11-28 用户回传 15/15 exact PASS；双副本复用、D Graph、配对、释放、P 推送及模型服务不变核查通过，生成及总退出码 0） | 验收成功 | Eager/Prefix 基线与 pull/push 已分别通过 PD-V53/V54/V55；本组合不关闭既有 Attention 前缀一致性问题 |
| [PD-V53](#pd-v53) | 第 7 步准备：Attention DP2/EP2 非 PD 离线基线，load、Graph 关闭 / Prefix 开启 | 已接入（C++ 调度/EP 协调及前缀缓存，CUDA Eager；Python 后台编排与证据核查） | 已通过（2026-11-28 用户回传 15/15 录制 PASS；双 rank Eager/前缀复用、归档及 P/PD Router 不变核查通过，生成及总退出码 0） | 验收成功 | 已用于 PD-V54 pull 与 PD-V55 push 对照通过；本项仅为该配置非 PD 基线验收 |
| [PD-V54](#pd-v54) | 第 7 步并行组合：Attention DP2/EP2→Attention DP2/EP2、load、pull、双端 Eager / Prefix 开启 | 已接入（C++ 调度/EP 协调与前缀复用，CUDA Eager/IPC；Python 后台编排与证据核查） | 已通过（2026-11-28 用户回传 15/15 exact PASS；双副本复用、Eager、配对、释放、D 拉取及 P 不重启核查通过，生成及总退出码 0） | 验收成功 | 同配置 PD-V55 push 已通过；当前 Attention 基础矩阵 8/8 配置验收成功，其他并行组合及既有前缀一致性问题独立待验 |
| [PD-V55](#pd-v55) | 第 7 步并行组合：Attention DP2/EP2→Attention DP2/EP2、load、push、双端 Eager / Prefix 开启 | 已接入（C++ 调度/EP 协调与前缀复用，CUDA Eager/IPC；Python 后台编排与证据核查） | 已通过（2026-11-28 用户回传 15/15 exact PASS；双副本复用、Eager、配对、释放、P 推送及模型服务不变核查通过，生成及总退出码 0） | 验收成功 | 本配置完成，Attention 基础矩阵 8/8 配置通过；普通 TP1→TP2 pull 已单列 PD-V56 验收，其他并行范围独立待验 |
| [PD-V56](#pd-v56) | 第 7 步并行组合：普通 TP1→TP2、pull、双端 Eager / Prefix 关闭 | 已接入（C++ 调度/分片映射与资源管理，CUDA Eager/IPC；Python 后台编排与证据核查） | 已通过（2026-11-28 用户回传续验 15/15 exact PASS；分片配对、D 双 rank Eager/NCCL、释放与实际拉取核查通过，生成及总退出码 0） | 验收成功 | 原冷启动配置 FAIL 保留；同配置 push 已单列 PD-V57 验收成功；反向同配置 pull/push 见 PD-V58/V59，混合部署另验；本次沿用已加载的服务版本 |
| [PD-V57](#pd-v57) | 第 7 步并行组合：普通 TP1→TP2、push、双端 Eager / Prefix 关闭 | 已接入（C++ 调度/分片映射与资源管理，CUDA Eager/IPC；Python 后台编排与证据核查） | 已通过（2026-11-28 用户回传 15/15 exact PASS；分片配对、D 双 rank Eager/NCCL、完成释放、P 推送及模型服务不变核查通过，生成及总退出码 0） | 验收成功 | 本项完成；反向同配置 pull/push 已通过 PD-V58/V59；不包含其他执行配置或混合部署 |
| [PD-V58](#pd-v58) | 第 7 步并行组合：普通 TP2→TP1、pull、双端 Eager / Prefix 关闭 | 已接入（C++ 调度/分片映射与资源管理，CUDA Eager/IPC；Python 编排，设备选择已修正） | 已通过（2026-11-28 用户回传续验 15/15 exact PASS；在线 TP1 对照、双源 rank、分片合并、Eager、释放及 D 拉取核查通过，生成及总退出码 0；原启动失败保留） | 验收成功 | 本项完成；同配置反向 push（PD-V59）也已通过，不扩大为其他配置或第 7 步整体验收 |
| [PD-V59](#pd-v59) | 第 7 步并行组合：普通 TP2→TP1、push、双端 Eager / Prefix 关闭 | 已接入（C++/CUDA 正式路径；Python 后台编排与证据核查） | 已通过（2026-11-28 用户回传 15/15 exact PASS；在线 TP1 对照、双源 rank、分片合并、Eager、释放、P 推送及模型服务不变核查通过，生成及总退出码 0） | 验收成功 | 本项完成；TP1→TP2 与 TP2→TP1 的 Eager/Prefix 关闭 pull/push 四种组合均通过，下一项混合部署 pull 见 PD-V60；其他配置/规模与策略分别待验 |
| [PD-V60](#pd-v60) | 第 7 步混合部署：P Attention DP2/EP2 → D 普通 TP1、pull、Eager / Prefix 关闭 | 已接入（C++ 调度/协议/布局适配、CUDA 计算与 IPC；Python 后台编排及证据核查） | 已通过（2026-11-28 用户回传 15/15 exact PASS；双源副本、连续到分页 KV、Eager、完成释放及 D 拉取核查通过，生成及总退出码 0） | 验收成功 | 本项完成；P=[0,2]、D=[3]、完整 TP1=[1]，D/full/8001 不变；同配置 push 另列 PD-V61，其他混合方向/配置待验 |
| [PD-V61](#pd-v61) | 第 7 步混合部署：P Attention DP2/EP2 → D 普通 TP1、push、Eager / Prefix 关闭 | 已接入（C++/CUDA 正式路径；Python 后台编排与证据核查） | 已通过（2026-11-28 用户回传 15/15 exact PASS；双源副本、连续到分页 KV、Eager、完成释放、P 推送及模型服务不变核查通过，生成及总退出码 0） | 验收成功 | 本方向 pull/push 均通过；下一项反向普通 TP1 → Attention DP2/EP2 pull/push 见 PD-V62/V63，其他配置/规模待验 |
| [PD-V62](#pd-v62) | 第 7 步混合部署：P 普通 TP1 → D Attention DP2/EP2、pull、Eager / Prefix 关闭 | 已接入（既有 C++/CUDA 正式路径；Python 三级接受规则） | 部分通过（原 13/15 exact PASS；原生贪心对照 Top5 接受见 PD-E02；历史运行核查 6/6 PASS、退出码 0，见 PD-E03） | 未验收 | 按用户要求暂停第 7 步后续测试与补证；已通过的运行核查不重跑；PD-E05 已确认两项未决正式请求的 actual/reference 均无候选证据，不能完成三级判定；保留待验，候选接口及构建扩展已撤回 |
| [PD-E02](#pd-e02) | V62 两条原生贪心候选证据按新规则重判 | 已完成（Python 离线重判，用户回传证据） | 已通过（2/2 Top5 接受；exact WARNING、near-tie SKIP；退出码 0） | 验收成功 | 保留原报告；不替代采样、原 PD 请求候选或 KV/运行核查 |
| [PD-E03](#pd-e03) | V62 原始运行快照的独立运行核查 | 已完成（Python 离线核查，原 C++/CUDA 服务证据） | 已通过（2026-11-28 用户回传 6/6 PASS、退出码 0；21 次交接完成释放，D 副本请求 [11,10]，D 拉取 504 批/1271660544 字节） | 验收成功 | 本范围完成，不重复启动；生成接受、当前服务状态及 KV 内容逐元素一致性另验 |
| [PD-E04](#pd-e04) | 历史候选接口的 Python 回归（相关功能已撤回） | 已撤回（代理纠正超范围实现，仅保留历史证据） | 历史版本 67/67 Python PASS；未编译、未运行 GPU | 已撤回 | 不作为当前功能或验收结论；候选接口、配套检查和后台构建工具已删除 |
| [PD-E05](#pd-e05) | 第 7 步续测前任务、恢复身份与已有证据核查 | 已完成（Python 只读核查；用户服务器回传） | 已通过（2026-11-28 用户回传 6/6 PASS、退出码 0；当时无未结束任务，Router/P/D/full 健康空闲且身份一致） | 验收成功 | 仅本次快照；两项未决正式请求双侧均无候选，生成未验收；不重复执行本次核查 |
| [PD-V63](#pd-v63) | 第 7 步混合部署：P 普通 TP1 → D Attention DP2/EP2、push、Eager / Prefix 关闭 | 已接入（既有 C++/CUDA 正式路径；结果目录内 Python 测试辅助文件） | 部分通过（2026-11-28 用户回传生成 13/15 exact PASS、两项缺候选 FAIL；运行核查 6/6 PASS 见 PD-E06；生成及总退出码 1） | 部分验收 | 按用户要求暂停第 7 步后续测试与补证；本轮已结束，临时进程清理 PASS；采样第 4 个、并发 4 第 7 个 Token 分歧待补证据，不重复启动 |
| [PD-E06](#pd-e06) | V63 push 的独立运行核查 | 已完成（C++/CUDA 服务证据；Python 核查，用户服务器回传） | 已通过（6/6 PASS、退出码 0；21 次请求完成释放，双目标副本 [11,10]，P 推送 504 批/1271660544 字节，D 无拉取增量） | 验收成功 | 仅本轮运行核查范围；不替代生成准确性、KV 逐元素一致性或性能验收；不重跑 |
| [PD-E01](#pd-e01) | 普通 TP 冷启动证据：页池初始化后采集页大小 | 已修正（C++ 采集顺序；Python 冷启动回归） | 已通过（2026-11-28 用户回传 evidence 10/10 PASS、退出码 0；冷启动双 rank 页长 256，首次与后续快照一致） | 验收成功 | 本项控制回归完成；真实模型生成已独立通过 PD-V56；该控制回归不替代服务重启后的冷启动 GPU 验证 |
| [PD-V01](#pd-v01) | C++/CUDA 编译与加载 | 已实现 | 已通过（2026-11-27 用户确认） | 验收成功 | 重装后编译与 protocol 分列 PD-V41/V42，实际加载路径与摘要待归档 |
| [PD-V02](#pd-v02) | 协议与逻辑映射（protocol） | 已实现 | 已通过（配对修复后用户回传 41/41 PASS，退出码 0） | 验收成功 | 本次控制回归完成；真实模型集成见 PD-V29/PD-02 |
| [PD-V03](#pd-v03) | Router 重试边界（router） | 已实现 | 已通过（配对修复后用户回传 20/20 PASS，退出码 0） | 验收成功 | 本次重试边界回归完成；真实服务故障矩阵见 PD-13 |
| [PD-V04](#pd-v04) | 真实 GPU 传输（ipc） | 已实现 | 已通过（24/24） | 验收成功 | 真实模型与 D→P 集成见 PD-22 |
| [PD-V05](#pd-v05) | 非 PD 单请求生成基线（普通 TP1） | 已实现 | 已通过（用户回传 1/1，退出码 0） | 验收成功 | 用同模型、同配置开展 PD exact 对照 |
| [PD-V06](#pd-v06) | 第 6 步生成正确性：pull、TP1→TP1、Graph/Prefix 关闭 | 已接入 | 已通过（用户回传 15/15 exact PASS，退出码 0；P=GPU 3、D=GPU 2） | 验收成功 | 本组合完成；push 单列 PD-V07，其他配置、回传及故障/性能独立验收 |
| [PD-V07](#pd-v07) | 第 6 步生成正确性：push、TP1→TP1、Graph/Prefix 关闭 | 已接入 | 已通过（用户回传 15/15 exact PASS，退出码 0；沿用 P=GPU 3、D=GPU 2 部署） | 验收成功 | 本组合完成；其他配置、回传及故障/性能独立验收 |
| [PD-V08](#pd-v08) | 第 8 步取消与资源释放：push、TP1→TP1、Graph/Prefix 关闭 | 已接入 | 已通过（用户回传 7/7 PASS，退出码 0） | 验收成功 | 本组合完成；pull 单列 PD-V09，其他配置及完整故障矩阵独立验收 |
| [PD-V09](#pd-v09) | 第 8 步取消与资源释放：pull、TP1→TP1、Graph/Prefix 关闭 | 已接入 | 已通过（用户回传 7/7 PASS，退出码 0） | 验收成功 | 本组合完成；其他配置及完整故障矩阵独立验收 |
| [PD-V64](#pd-v64) | 第 8 步取消与资源释放：普通 TP1→Attention DP2/EP2、pull、Eager/Prefix 关闭 | 已接入（C++/CUDA 正式生命周期；Python 编排与核查） | 已通过（2026-11-28 用户回传 7/7 PASS、退出码 0；拒绝、四阶段取消与首输出后断连通过，释放/健康及身份不变核查通过） | 验收成功 | 本组合完成，不重跑；第 7 步未决生成与其他生命周期配置仍独立待验 |
| [PD-V65](#pd-v65) | 第 8 步取消与资源释放：普通 TP1→Attention DP2/EP2、push、Eager/Prefix 关闭 | 已接入（C++/CUDA 正式生命周期；Python 编排与核查） | 已通过（2026-11-28 用户回传 7/7 PASS、退出码 0；释放/健康核查、临时进程清理通过，总退出码 0） | 验收成功 | 本组合完成，不重跑；原 P/D/full 保留，不扩大为全部生命周期、故障或性能验收 |
| [PD-V10](#pd-v10) | 第 6 步生成正确性：pull、TP1→TP1、Graph 开启 / Prefix 关闭 | 已接入 | 已通过（用户回传 15/15 exact PASS；D/对照 Graph 回放核查通过；总退出码 0） | 验收成功 | 本组合完成；同配置 push 单列 PD-V11，Prefix 开启、其他并行组合及性能独立验收 |
| [PD-V11](#pd-v11) | 第 6 步生成正确性：push、TP1→TP1、Graph 开启 / Prefix 关闭 | 已接入 | 已通过（用户回传 15/15 exact PASS；D/对照 Graph 回放核查通过；总退出码 0） | 验收成功 | 本组合完成；Prefix 开启配置见 PD-V12～V15；其他并行组合及性能独立验收 |
| [PD-V12](#pd-v12) | 第 6 步生成正确性：pull、TP1→TP1、Graph/Prefix 开启 | 已接入 | 已通过（用户回传 15/15 exact PASS；Graph 回放与前缀复用核查通过；总退出码 0） | 验收成功 | 本组合完成；同配置 push 单列 PD-V13，其他组合、回传与性能独立验收 |
| [PD-V13](#pd-v13) | 第 6 步生成正确性：push、TP1→TP1、Graph/Prefix 开启 | 已接入 | 已通过（用户回传 15/15 exact PASS；Graph 回放与前缀复用核查通过；总退出码 0） | 验收成功 | 本组合完成；Graph 关闭 / Prefix 开启配置见 PD-V14/V15；其他组合、回传与性能独立验收 |
| [PD-V14](#pd-v14) | 第 6 步生成正确性：pull、TP1→TP1、Graph 关闭 / Prefix 开启 | 已接入 | 已通过（用户回传 15/15 exact PASS；Eager 执行与前缀复用核查通过；总退出码 0） | 验收成功 | 本组合完成；同配置 push 单列 PD-V15，其他并行组合、回传与性能独立验收 |
| [PD-V15](#pd-v15) | 第 6 步生成正确性：push、TP1→TP1、Graph 关闭 / Prefix 开启 | 已接入 | 已通过（用户回传 15/15 exact PASS；Eager 执行与前缀复用核查通过；总退出码 0） | 验收成功 | 本组合完成；进入第 7 步其他并行组合，回传与性能独立验收 |
| [PD-V16](#pd-v16) | 第 7 步准备：非 PD TP2 离线基线，Graph/Prefix 关闭 | 已接入（Python 录制与配置校验） | 已通过（用户回传 15/15 PASS；两个 rank 的 NCCL 调用各增加 3864 次；总退出码 0） | 验收成功 | 完整 TP2 基线已供 PD-V17/V18 使用；更换配置须录制对应基线，基线录制与 PD exact 分别验收 |
| [PD-V17](#pd-v17) | 第 7 步并行组合：pull、TP2→TP2、Graph/Prefix 关闭 | 已接入（离线对照入口） | 已通过（用户回传 15/15 exact PASS；P/D 各 rank 的 NCCL 与 D 端实际 KV 传输核查通过；总退出码 0） | 验收成功 | 本组合完成；保持 P=[0,2]、D=[1,3]，同配置 push 单列 PD-V18；其他配置与规模独立验收 |
| [PD-V18](#pd-v18) | 第 7 步并行组合：push、TP2→TP2、Graph/Prefix 关闭 | 已接入（离线对照入口） | 已通过（用户回传 15/15 exact PASS；P/D 各 rank 的 NCCL 与 P 端本轮推送增量核查通过；总退出码 0） | 验收成功 | 本组合完成；其他执行配置、并行规模、回传及性能独立验收 |
| [PD-V19](#pd-v19) | 第 7 步准备：非 PD TP2 离线基线，Graph 开启 / Prefix 关闭 | 已接入（复用离线录制入口） | 已通过（用户回传录制及总退出码 0；两个 rank 的 Graph 捕获各增加 20 次、回放各增加 140 次、NCCL 各增加 4344 次） | 验收成功 | 本基线已供 PD-V20/V21 pull/push 使用；更换配置须录制对应基线 |
| [PD-V20](#pd-v20) | 第 7 步并行组合：pull、TP2→TP2、D Graph 开启 / Prefix 关闭 | 已接入（离线对照入口；Python 部署编排与证据核查） | 已通过（用户回传 15/15 exact PASS；D 各 rank Graph 捕获增加 21 次、回放增加 161 次；两端 NCCL 和 D 端 KV 拉取核查通过；总退出码 0） | 验收成功 | 本组合完成；同配置 push 见 PD-V21；其他配置、规模及故障/性能独立验收 |
| [PD-V21](#pd-v21) | 第 7 步并行组合：push、TP2→TP2、D Graph 开启 / Prefix 关闭 | 已接入（离线对照入口；Python 证据核查） | 已通过（用户回传 15/15 exact PASS；D 各 rank Graph 捕获增加 21 次、回放增加 161 次；两端 NCCL 和 P 端本轮推送增量核查通过；总退出码 0） | 验收成功 | 本组合完成；Graph/Prefix 开启的对照基线见 PD-V22，对应 pull/push 已通过（PD-V23/V24），Eager/Prefix pull/push 也已通过（PD-V26/V27）；其他规模、回传与故障/性能独立验收 |
| [PD-V22](#pd-v22) | 第 7 步准备：非 PD TP2 离线基线，Graph/Prefix 均开启 | 已接入（离线录制入口；独立 Python 编排命令） | 已通过（用户回传 15/15 PASS；两个 rank 的 Graph/NCCL/前缀复用增量及基线完整性检查通过；录制与总退出码 0） | 验收成功 | 本基线已用于 PD-V23 pull 与 PD-V24 push；保留首次准备失败证据 |
| [PD-V23](#pd-v23) | 第 7 步并行组合：pull、TP2→TP2、P/D Prefix 开启，P Eager / D Graph | 已接入（正式生成入口；独立 Python 编排与证据核查命令） | 已通过（用户回传 15/15 exact PASS；两端 NCCL、D Graph/拉取和 P 实际前缀复用核查通过；生成及总退出码 0） | 验收成功 | 本组合完成；同配置 push 已通过（PD-V24），其他组合与回传/性能分别验收 |
| [PD-V24](#pd-v24) | 第 7 步并行组合：push、TP2→TP2、P/D Prefix 开启，P Eager / D Graph | 已接入（正式生成入口；独立 Python 证据核查命令） | 已通过（用户回传 15/15 exact PASS；两端 NCCL、D Graph、P 前缀复用及 P 端推送增量核查通过；生成及总退出码 0） | 验收成功 | 本组合完成；TP2 Eager/Prefix 基线及 pull/push 已通过（PD-V25/V26/V27）；其他并行模式与回传/性能分别验收 |
| [PD-V25](#pd-v25) | 第 7 步准备：非 PD TP2 离线基线，Graph 关闭 / Prefix 开启 | 已接入（正式录制入口；独立 Python 编排与证据核查命令） | 已通过（用户回传 15/15 PASS；两个 rank 的 Eager/NCCL/前缀复用增量、基线完整性及 P 保持不变核查通过；Graph 捕获/回放增量为 0，录制及总退出码 0） | 验收成功 | 本基线已用于 PD-V26 pull 与 PD-V27 push；更换配置须录制对应基线 |
| [PD-V26](#pd-v26) | 第 7 步并行组合：pull、TP2→TP2、Graph 关闭 / 双端 Prefix 开启 | 已接入（正式生成入口；独立 Python 编排与证据核查命令） | 已通过（用户回传 15/15 exact PASS；D Eager、两端 NCCL、P 前缀复用及 D 拉取增量核查通过；两端 Graph 捕获/回放增量均为 0，生成及总退出码 0） | 验收成功 | 本组合完成；同配置 push 已通过（PD-V27），其他并行模式、回传及性能分别验收 |
| [PD-V27](#pd-v27) | 第 7 步并行组合：push、TP2→TP2、Graph 关闭 / 双端 Prefix 开启 | 已接入（正式生成入口；独立 Python 证据核查命令） | 已通过（用户回传 15/15 exact PASS；D Eager、两端 NCCL、P 前缀复用及 P 端推送增量核查通过；两端 Graph 捕获/回放增量均为 0，生成及总退出码 0） | 验收成功 | 本组合完成；TP2→TP2 和普通 DP2×TP1/load 各自基础八种配置均通过；异构 TP、Attention DP/EP、其他规模与策略及回传/性能分别待验 |
| [PD-V28](#pd-v28) | 第 7 步准备：普通 DP2×TP1 非 PD 离线基线，Graph/Prefix 关闭 | 已接入（正式服务与录制入口；独立 Python 编排与证据核查命令） | 已通过（用户回传 15/15 PASS；两个副本各增加 Eager Decode 70 次，Graph 捕获/回放增量为 0；基线完整性与 P 保持不变核查通过，录制及总退出码 0） | 验收成功 | 本基线已用于 PD-V29 pull 和 PD-V31 push，负载策略全量行为另验 |
| [PD-V29](#pd-v29) | 第 7 步并行组合：普通 DP2×TP1→DP2×TP1、load、pull、Graph/Prefix 关闭 | 已接入（C++ 配对与调度、CUDA IPC；Python 正式入口与证据核查） | 已通过（用户回传 15/15 exact PASS；两端副本各承接 [11,10] 请求，D 实际 Decode 与拉取、两端可达配对核查通过；生成及总退出码 0） | 验收成功 | 本组合完成；普通 DP2×TP1/load 基础八种配置均通过，其他规模、策略及混合部署另验 |
| [PD-V30](#pd-v30) | 第 2 步补充：P/D 副本配对控制回归，35 个 case | 已接入（正式 C++ 控制逻辑；Python 注入拓扑/RPC） | 已通过（用户回传 35/35 PASS、退出码 0；范围限配对控制，首次缺字段失败保留为历史） | 验收成功 | 本项完成；protocol/router 回归及 PD-V29 真实模型 pull 也已通过，push 真实模型配对也已通过（PD-V31） |
| [PD-V31](#pd-v31) | 第 7 步并行组合：普通 DP2×TP1→DP2×TP1、load、push、Graph/Prefix 关闭 | 已接入（C++ 配对与调度、CUDA IPC；Python 核查已按 P/D 职责修正） | 已通过（用户回传生成 15/15 exact PASS、退出码 0；历史快照复核 PASS、退出码 0，配对、双副本执行、双方 21 次交接完成/释放及 P 推送增量均通过；原脚本 FAIL 保留） | 验收成功 | 本组合完成；普通 DP2×TP1/load 基础八种配置均通过，原始误报及复核证据保留；其他规模与策略另验 |
| [PD-V32](#pd-v32) | 第 7 步准备：普通 DP2×TP1 非 PD 离线基线，Graph 开启 / Prefix 关闭 | 已接入（正式完整服务与录制入口；Python 编排与证据核查） | 已通过（用户回传 15/15 录制 PASS；两个副本各新增 Graph 捕获 10 次、回放 70 次；基线完整性与 P 保持不变核查通过，录制及总退出码 0） | 验收成功 | 本基线已用于普通 DP2 pull/push（PD-V33/V34）；本项仅验收基线 |
| [PD-V33](#pd-v33) | 第 7 步并行组合：普通 DP2×TP1→DP2×TP1、load、pull、P Eager / D Graph、Prefix 关闭 | 已接入（正式 C++ 配对/调度、CUDA IPC/Graph；Python 编排与证据核查） | 已通过（用户回传 15/15 exact PASS；两端请求分配 [11,10]，D 捕获增量 [11,10]、回放增量 [81,80]，配对、完成释放及 D 拉取增量核查通过；生成及总退出码 0） | 验收成功 | 本组合完成；普通 DP2×TP1/load 基础八种配置均通过；其他规模与策略、回传及压力/性能另验 |
| [PD-V34](#pd-v34) | 第 7 步并行组合：普通 DP2×TP1→DP2×TP1、load、push、P Eager / D Graph、Prefix 关闭 | 已接入（正式 C++ 配对/调度、CUDA IPC/Graph；Python 编排与证据核查） | 已通过（用户回传 15/15 exact PASS；两端请求分配 [10,11]，D 捕获增量 [10,11]、回放增量 [80,81]，配对、完成释放及 P 推送增量核查通过；生成及总退出码 0） | 验收成功 | 本组合完成；普通 DP2×TP1/load 基础八种配置均通过；其他规模与策略、回传及压力/性能另验 |
| [PD-V35](#pd-v35) | 第 7 步准备：普通 DP2×TP1 非 PD 离线基线，Graph/Prefix 均开启 | 已接入（C++ 调度、CUDA Graph/Prefix；Python 服务切换与录制核查） | 已通过（2026-11-27 用户明确确认“已经全部pass”；范围为 15 个录制用例、双副本 Graph/前缀复用、基线完整性及 P/Router 不变核查；详细目录与计数未回传，本地未代跑） | 验收成功 | 对应普通 DP2 pull/push 已通过（PD-V36/V37）；本基线条目不代表 PD exact 通过 |
| [PD-V36](#pd-v36) | 第 7 步并行组合：普通 DP2×TP1→DP2×TP1、load、pull、P Eager / D Graph、双端 Prefix 开启 | 已接入（正式 C++ 配对/调度/前缀复用、CUDA Graph/IPC；Python 编排与证据核查） | 已通过（2026-11-27 用户明确确认“全部pass”；范围为 15 个 exact 用例及双副本前缀复用、Graph、配对、完成释放和实际拉取核查；详细目录与计数未回传，本地未代跑） | 验收成功 | 本组合完成；同配置 push 及 Eager/Prefix pull/push 均通过（PD-V37/V39/V40）；其他规模与策略另验 |
| [PD-V37](#pd-v37) | 第 7 步并行组合：普通 DP2×TP1→DP2×TP1、load、push、P Eager / D Graph、双端 Prefix 开启 | 已接入（正式 C++ 配对/调度/前缀复用、CUDA Graph/IPC；Python 编排与证据核查） | 已通过（2026-11-27 用户明确确认“全部pass了”；范围为 15 个 exact 用例及双副本前缀复用、D Graph、配对、完成释放、P 端实际推送和服务保持不变核查；详细目录与计数未回传，本地未代跑） | 验收成功 | 本组合完成；Eager/Prefix 基线及对应 pull/push 均通过（PD-V38/V39/V40）；其他规模与策略另验 |
| [PD-V38](#pd-v38) | 第 7 步准备：普通 DP2×TP1 非 PD 离线基线，load、Graph 关闭 / Prefix 开启 | 已接入（正式 C++ 调度/缓存、CUDA Eager；Python 编排与基线录制命令） | 已通过（2026-11-27 用户明确确认“全部pass”；范围为 15 个录制用例及双副本 Eager/前缀复用、Graph 关闭、基线完整性和 P/Router 不变核查；详细目录与计数未回传，本地未代跑） | 验收成功 | 本基线已用于普通 DP Eager/Prefix pull/push（PD-V39/V40）；基线条目不替代对应 PD 验收 |
| [PD-V39](#pd-v39) | 第 7 步并行组合：普通 DP2×TP1→DP2×TP1、load、pull、双端 Eager/Prefix | 已接入（正式 C++ 配对/调度/缓存、CUDA Eager/IPC；Python 编排与证据核查命令） | 已通过（2026-11-27 用户明确确认“全部pass”；范围为 15 个 exact 用例及双副本前缀复用、D Eager、Graph 关闭、配对、完成释放、D 实际拉取和 P/Router 不变核查；详细目录与计数未回传，本地未代跑） | 验收成功 | 本组合与同配置 push（PD-V40）均完成；其他并行模式、回传及压力/性能另验 |
| [PD-V40](#pd-v40) | 第 7 步并行组合：普通 DP2×TP1→DP2×TP1、load、push、双端 Eager/Prefix | 已接入（正式 C++ 配对/调度/缓存、CUDA Eager/IPC；Python 编排与证据核查命令） | 已通过（2026-11-27 用户明确确认“全部pass”；范围为 15 个 exact 用例及双副本前缀复用、D Eager、Graph 关闭、配对、完成释放、P 端实际推送与服务不变核查；详细目录与计数未回传，本地未代跑） | 验收成功 | 本组合完成；普通 DP2×TP1/load 基础八种配置全部通过；其他并行模式、回传及压力/性能仍待验，不代表第 7 步整体结束 |
| [PD-01](#pd-01) | C++/CUDA 核心迁移 | 已接入 | 已通过（构建、三组回归及 TP1 八种配置、TP2 Eager 无前缀 pull/push、D Graph 无前缀 pull/push、D Graph/双端 Prefix pull/push 及 Eager/双端 Prefix pull/push；以及普通 DP2×TP1 load、Eager pull/push、D Graph pull/push 及双端 Prefix 开启的 D Graph pull/push 和 Eager pull/push，见 PD-V06/V07/V10～V27/PD-V29/PD-V31/PD-V33/PD-V34/PD-V36/PD-V37/PD-V39/PD-V40） | 部分验收 | 补其他生成组合、生命周期与压力验收 |
| [PD-02](#pd-02) | 单机 PD 八阶段整体交付 | 部分实现 | 已通过（四项基础验证、非 PD 基线及 TP1 八种配置、TP2 Eager 无前缀 pull/push 和 D Graph 无前缀 pull/push；含 TP2 Graph/Prefix 基线及对应 pull/push，以及 TP2 Eager/Prefix 基线及对应 pull/push，以及普通 DP2 基线（含 Eager/Prefix）和 load、Eager pull/push、D Graph pull/push 和双端 Prefix 开启的 D Graph pull/push 和 Eager pull/push，见 PD-V01～V40 各自范围） | 部分验收 | 补其余部署/配置、压力与性能验收 |
| [PD-03](#pd-03) | MoE KV 使用量 JSON 构建修复 | 已实现 | 已通过（构建检查） | 部分验收 | 核对 KV 使用量响应及真实模型对照 |
| [PD-04](#pd-04) | GGUF 完整版本升级与 AVX 兼容 | 已接入（上游完整组件） | 部分通过（静态完整性） | 未验收 | 服务器构建，复验元数据、量化及正式模型 |
| [PD-05](#pd-05) | GGUF IQK R4 指令集兼容 | 已接入（随完整版本升级） | 部分通过（静态 Review） | 未验收 | 与 PD-04 一并验证 CPU 能力选择及普通点积 |
| [PD-06](#pd-06) | PD 准确性判定规则 | 已调整（现有 Python 比较器逐级接受；不扩展正式推理接口） | 撤回后 18/18 Python 规则回归通过；PD 缺候选的用例仍未完成比较 | 部分验收 | exact → top5 → top5_near_tie 任一通过即接受，未通过单项 WARNING，不运行 numeric；缺证据如实记录 |
| [PD-07](#pd-07) | 普通 DP×TP / Attention DP/EP 四种组合 | 已接入 | 部分通过（普通 TP1→TP1 八种执行配置及 TP2→TP2 Eager 无前缀 pull/push、D Graph 无前缀 pull/push、D Graph/双端 Prefix pull/push 及 Eager/双端 Prefix pull/push；TP2 见 PD-V17/V18/V20/V21/V23/V24/V26/V27；普通 DP2×TP1 load、Eager pull/push、D Graph pull/push 及双端 Prefix 开启的 D Graph pull/push 和 Eager pull/push 见 PD-V29/PD-V31/PD-V33/PD-V34/PD-V36/PD-V37/PD-V39/PD-V40；Attention DP2/EP2→Attention DP2/EP2 load、Eager、Prefix 关闭 pull/push 见 PD-V45/V46，D Graph 开启 / Prefix 关闭 pull/push 见 PD-V48/V49；双端 Prefix 开启 / D Graph pull/push 见 PD-V51/V52，双端 Eager/Prefix pull/push 见 PD-V54/V55；普通 TP1→TP2 Eager/Prefix 关闭的 pull/push 见 PD-V56/V57，反向 TP2→TP1 pull/push 见 PD-V58/V59；混合 P Attention DP2/EP2 → D 普通 TP1、Eager/Prefix 关闭 pull/push 见 PD-V60/V61） | 部分验收 | 按用户要求暂停第 7 步后续测试与补证；本轮反向 pull（PD-V62）原 13/15 exact PASS；原生贪心对照已按 Top5 接受，历史运行核查已通过 PD-E03，正式请求候选证据仍待补；push（PD-V63）运行核查 6/6 PASS（PD-E06）、生成 13/15 exact PASS，两项缺候选未通过；其余配置/规模/策略另列，不扩大收尾矩阵 |
| [PD-08](#pd-08) | Qwen2 MoE 普通进程 DP×TP | 已接入 | 已通过（构建、普通 TP1/TP2 基线，含 TP2 Graph/Prefix 开启及 Eager/Prefix 开启；TP1 PD 生成及 TP2 Eager 无前缀 pull/push、D Graph 无前缀 pull/push、D Graph/双端 Prefix pull/push 及 Eager/双端 Prefix pull/push；普通 DP2×TP1 非 PD 基线及双副本实际执行通过，普通 DP2×TP1 load、Eager pull/push、D Graph pull/push 及双端 Prefix 开启的 D Graph pull/push 和 Eager pull/push 也通过，见 PD-V16～V40；普通 TP1→TP2 Eager/Prefix 关闭 pull/push 已通过 PD-V56/V57，反向 TP2→TP1 pull/push 已通过 PD-V58/V59） | 部分验收 | 补异构 TP 其他执行配置、普通 DP 其他规模与策略及混合部署 |
| [PD-09](#pd-09) | KV 重分片、映射与布局对齐 | 已接入 | 已通过（protocol / IPC 用例；同 TP 的真实模型交接，含 PD-V17/V18 TP2 pull/push；普通 TP1→TP2 Eager/Prefix 关闭 pull/push 的真实分片交接见 PD-V56/V57，TP2→TP1 pull/push 真实分片合并见 PD-V58/V59） | 部分验收 | 其余真实模型重分片、布局互转与副本隔离分别待验 |
| [PD-10](#pd-10) | Router 服务路由、P/D 配对 | 已接入 | 已通过（配对修复后 Router 20/20；新增副本配对控制 35/35，普通 DP2×TP1 load、Eager pull/push、D Graph pull/push 及双端 Prefix 开启的 D Graph pull/push 和 Eager pull/push 真实配对与生成通过，见 PD-V03/PD-V30/PD-V29/PD-V31/PD-V33/PD-V34/PD-V36/PD-V37/PD-V39/PD-V40） | 部分验收 | 第9步约定的 [28 项主要用例](#pd-step9-case-plan) 已全部验收成功（A8、B4、C6、D4、E4、F2）；2026-11-29用户回传C06两端最终PASS，总退出码0、正常清理；PD-34另有15/15控制回归通过，独立于原28项；原FAIL历史保留，其余73项仍暂缓，不代表完整矩阵或性能验收 |
| [PD-11](#pd-11) | 服务注册与健康检查 | 已接入 | 已通过（健康/重启用例；用户确认 full0 实服务就绪；第9步D组P/D正式周期探测的连续3次失败摘除、2次成功恢复四项验收成功） | 部分验收 | 其余健康配置与边界场景待验；C组注册/实例替换状态见对应条目 |
| [PD-12](#pd-12) | 八种服务级 Router 策略 | 已接入 | 已通过（八策略基本用例；第9步 A组8条核心真实分发路径验收成功，7项验D、kv_aware验P，逐项见下行） | 部分验收 | 精简范围中的健康过滤、恢复、会话与配置代表场景已通过（B/D/E/F）；服务管理见C组，其他端与策略边界仍待验，P端kv_aware不代表D端覆盖 |
| [S09-A01_d](#s09-a01-d) | 第9步：D round_robin 实际分发，1P+2D、TP1、pull、Eager、Prefix 关闭 | 已接入（正式 C++ Router/服务；Python 观测与核查） | 用户回传本项 PASS，4 请求、32 Token，选路、请求完成和释放核查通过；整批停止于下一项，后续日志确认服务正常卸载、无强杀/残留 | 验收成功 | 保留本项通过，不重复执行 |
| [S09-A02_d](#s09-a02-d) | 第9步：D random 实际分发，同 A01 部署 | 已接入（正式 C++ Router/服务；Python 观测与核查） | 用户确认“第9步 A组剩余七策略续验: PASS”，含本项合法健康目标、实际请求及释放核查 | 验收成功 | 本项完成，不要求少量请求均匀分布；保留首次启动超时FAIL，续验通过不证明原超时根因已定位 |
| [S09-A03_d](#s09-a03-d) | 第9步：D power_of_two 实际分发，同 A01 部署 | 已接入（正式 C++ Router/服务；Python 观测与核查） | 用户确认七项续验PASS；真实后台生成形成负载差，按有效负载选较低者，核查实际请求和释放 | 验收成功 | 本项完成，不扩大为压力或性能验收 |
| [S09-A05_d](#s09-a05-d) | 第9步：D cache_aware 实际分发，同 A01 部署 | 已接入（正式 C++ Router/服务；Python 观测与核查） | 用户确认七项续验PASS；根据请求历史优先选择唯一高前缀匹配目标，核查实际请求和释放 | 验收成功 | 本项完成；本策略历史匹配不等于D端真实KV缓存命中 |
| [S09-A13_d](#s09-a13-d) | 第9步：D consistent_hash 实际分发，同 A01 部署 | 已接入（正式 C++ Router/服务；Python 观测与核查） | 用户确认七项续验PASS；固定会话键覆盖两服务，核对哈希目标与重复稳定性、实际请求和释放 | 验收成功 | 本项完成；服务增减与身份变更另验 |
| [S09-A14_d](#s09-a14-d) | 第9步：D rendezvous_hash 实际分发，同 A01 部署 | 已接入（正式 C++ Router/服务；Python 观测与核查） | 用户确认七项续验PASS；固定会话键覆盖两服务，核对哈希目标与重复稳定性、实际请求和释放 | 验收成功 | 本项完成；服务增减与身份变更另验 |
| [S09-A15_d](#s09-a15-d) | 第9步：D sticky_least_loaded 实际分发，同 A01 部署 | 已接入（正式 C++ Router/服务；Python 观测与核查） | 用户确认七项续验PASS；新会话按活跃会话数选择，实际形成计数差，核查请求与释放 | 验收成功 | 本项完成；不健康旧绑定过滤与会话失效/迁移另验 |
| [S09-A11_p](#s09-a11-p) | 第9步：P kv_aware 实际分发，2P+1D、TP1、pull、Eager、仅P Prefix开启 | 已接入（正式 C++ Router/服务；Python 观测与核查） | 用户确认七项续验PASS；核对P原生缓存页、真实发布记录及唯一高前缀匹配选路、请求与释放 | 验收成功 | 本项完成；仅验P，不扩大为D端kv_aware正向缓存选择通过 |
| [S09-B01_d](#s09-b01-d) | 第9步：D round_robin 排除不健康服务，1P+2D、TP1、pull、Eager、Prefix关闭 | 正式 C++ Router/服务；Python 故障编排与观测 | 已通过（2026-11-29 用户确认B组PASS；非代理运行） | 验收成功 | 先正常轮询双D，再停止本轮一个D，保持登记并由周期探测标为不健康，4个新请求只选择健康D；本项共6请求 |
| [S09-B07_d](#s09-b07-d) | 第9步：D sticky_least_loaded 排除不健康绑定目标，同 B01_d 部署 | 正式 C++ Router/服务；Python 故障编排与观测 | 已通过（2026-11-29 用户确认B组PASS；非代理运行） | 验收成功 | 保存真实旧绑定，目标D停止后，旧会话及新会话只选择健康D；本项共6请求 |
| [S09-B01_p](#s09-b01-p) | 第9步：P round_robin 排除不健康服务，2P+1D、TP1、pull、Eager、Prefix关闭 | 正式 C++ Router/服务；Python 故障编排与观测 | 已通过（2026-11-29 用户确认B组PASS；非代理运行） | 验收成功 | 先正常轮询双P，再停止本轮一个P，保持登记并由周期探测标为不健康，4个新请求只选择健康P；本项共6请求 |
| [S09-B07_p](#s09-b07-p) | 第9步：P sticky_least_loaded 排除不健康绑定目标，同 B01_p 部署 | 正式 C++ Router/服务；Python 故障编排与观测 | 已通过（2026-11-29 用户确认B组PASS；非代理运行） | 验收成功 | 保存真实旧绑定，目标P停止后，旧会话及新会话只选择健康P；本项共6请求 |
| [S09-C01_d](#s09-c01-d) | 第9步：D新注册服务可选，1P+2D、TP1、pull、Eager、Prefix关闭 | 正式 C++ 管理/路由；Python测试编排与观测 | 已通过（用户回传最终报告，本项PASS，5请求/40 Token，整组正常清理） | 验收成功 | 本项完成，不重复执行；保留整组因两项实例替换失败而退出1的原报告 |
| [S09-C03_d](#s09-c03-d) | 第9步：D注销停止分流，同 C01_d 部署 | 正式 C++ 管理/路由；Python测试编排与观测 | 已通过（用户回传最终报告，本项PASS，6请求/48 Token，整组正常清理） | 验收成功 | 旧服务在线时注销停止分流及关联记录清理通过；不代表非空KV缓存清理 |
| [S09-C06_d](#s09-c06-d) | 第9步：D同URL更换实例清理旧身份，同 C01_d 部署 | 正式 C++ 管理/路由；PD-34修复后续验 | 已通过（2026-11-29用户回传最终PASS，6请求/48 Token；整批2/2，总/C06退出码均0） | 验收成功 | 身份清理、实际请求及正常清理通过，无强杀/残留；原FAIL保留；不代表非空KV目录、生成准确性或性能验收 |
| [S09-C01_p](#s09-c01-p) | 第9步：P新注册服务可选，2P+1D、TP1、pull、Eager、Prefix关闭 | 正式 C++ 管理/路由；Python测试编排与观测 | 已通过（用户回传最终报告，本项PASS，5请求/40 Token，整组正常清理） | 验收成功 | 本项注册及实际分流完成，不重复执行；非代理本地运行 |
| [S09-C03_p](#s09-c03-p) | 第9步：P注销停止分流，同 C01_p 部署 | 正式 C++ 管理/路由；Python测试编排与观测 | 已通过（用户回传最终报告，本项PASS，6请求/48 Token，整组正常清理） | 验收成功 | 旧服务在线时注销停止分流及关联记录清理通过；不代表非空KV缓存清理 |
| [S09-C06_p](#s09-c06-p) | 第9步：P同URL更换实例清理旧身份，同 C01_p 部署 | 正式 C++ 管理/路由；PD-34修复后续验 | 已通过（2026-11-29用户回传最终PASS，6请求/48 Token；整批2/2，总/C06退出码均0） | 验收成功 | 身份清理、实际请求及正常清理通过，无强杀/残留；原残留p0的FAIL保留；不代表非空KV目录、生成准确性或性能验收 |
| [S09-D04_d](#s09-d04-d) | 第9步：D连续失败达到阈值摘除，1P+2D、TP1、pull、Eager、Prefix关闭 | 正式 C++ 健康探测/注册表；Python故障编排和只读观测 | 已通过（2026-11-29 用户确认D组PASS；非代理运行） | 验收成功 | 同实例暂停HTTP父进程，连续失败1/2次仍健康，第3次摘除；随后真实请求仅去健康D |
| [S09-D05_d](#s09-d05-d) | 第9步：D连续成功达到阈值恢复，同D04_d部署与实例 | 正式 C++ 健康探测/注册表；Python故障编排和只读观测 | 已通过（2026-11-29 用户确认D组PASS；非代理运行） | 验收成功 | 摘除后继续探测；恢复同一进程，首个成功仍不接单，第2个成功恢复并实际接单，核查释放及正常卸载 |
| [S09-D04_p](#s09-d04-p) | 第9步：P连续失败达到阈值摘除，2P+1D、TP1、pull、Eager、Prefix关闭 | 正式 C++ 健康探测/注册表；Python故障编排和只读观测 | 已通过（2026-11-29 用户确认D组PASS；非代理运行） | 验收成功 | 同实例暂停HTTP父进程，连续失败1/2次仍健康，第3次摘除；随后真实请求仅去健康P |
| [S09-D05_p](#s09-d05-p) | 第9步：P连续成功达到阈值恢复，同D04_p部署与实例 | 正式 C++ 健康探测/注册表；Python故障编排和只读观测 | 已通过（2026-11-29 用户确认D组PASS；非代理运行） | 验收成功 | 摘除后继续探测；恢复同一进程，首个成功仍不接单，第2个成功恢复并实际接单，核查释放及正常卸载 |
| [S09-E02_d](#s09-e02-d) | 第9步：D闲置会话TTL到期后重新选择，1P+2D、TP1、pull、Eager、Prefix关闭 | 正式 C++ sticky路由；Python编排和只读绑定观测 | 已通过（2026-11-29 用户确认E组PASS；非代理运行） | 验收成功 | 配置TTL30秒，真实等待到期，同会话重选并建立新绑定；4请求 |
| [S09-E04_d](#s09-e04-d) | 第9步：D故障改绑后原服务恢复不强制迁回，同E02_d部署 | 正式 C++ sticky路由/健康探测；Python故障编排 | 已通过（2026-11-29 用户确认E组PASS；非代理运行） | 验收成功 | TTL7200秒，暂停/恢复本轮空闲HTTP父进程并保持实例，旧会话留在改绑目标，新会话能选恢复服务；7请求 |
| [S09-E02_p](#s09-e02-p) | 第9步：P闲置会话TTL到期后重新选择，2P+1D、TP1、pull、Eager、Prefix关闭 | 正式 C++ sticky路由；Python编排和只读绑定观测 | 已通过（2026-11-29 用户确认E组PASS；非代理运行） | 验收成功 | 配置TTL30秒，真实等待到期，同会话重选并建立新绑定；4请求 |
| [S09-E04_p](#s09-e04-p) | 第9步：P故障改绑后原服务恢复不强制迁回，同E02_p部署 | 正式 C++ sticky路由/健康探测；Python故障编排 | 已通过（2026-11-29 用户确认E组PASS；非代理运行） | 验收成功 | TTL7200秒，暂停/恢复本轮空闲HTTP父进程并保持实例，旧会话留在改绑目标，新会话能选恢复服务；7请求 |
| [S09-F01](#s09-f01) | 第9步：正式CLI未指定策略时P/D默认cache_aware，2P+1D、TP1、pull、Eager、Prefix关闭 | 正式Python CLI配置入口及C++ Registry/Router；只读观测 | 已通过（2026-11-29 用户确认F组PASS；非代理运行） | 验收成功 | 核对省略策略参数、解析默认值及实际生效策略；4次请求验证P选择唯一高前缀匹配目标、D正常完成及释放 |
| [S09-F05](#s09-f05) | 第9步：公共random被P round_robin/D cache_aware分别覆盖，同F01部署 | 正式Python CLI配置入口及C++ Registry/Router；只读观测 | 已通过（2026-11-29 用户确认F组PASS；非代理运行） | 验收成功 | 核对参数传递与实际策略；4次请求验证P双服务轮询、D接单及释放；D多候选策略行为由A05独立覆盖 |
| [PD-13](#pd-13) | 有条件的请求级重试 | 已接入 | 已通过Router 20/20及S12-06真实故障有界重试；S12-02/04流式输出后不重试拼接通过（2026-12-01用户回传） | 部分验收 | 本次TP1/Eager范围见S12条目；其他超时、重试与截止时间边界另验 |
| [PD-14](#pd-14) | P/D 容量背压与排队 | 部分实现 | 已通过S11-01～06及08：容量等待/恢复、显式预算、D等待取消、P等待超时、P侧LRU回收及压力下在途KV保护（用户回传） | 部分验收 | 第11步[8项核心用例](#pd-step11-core-plan)已通过7/8；2026-12-01用户回传08 PASS/exact，07保留FAIL并按用户要求停止复验；不扩大为完整压力或性能验收 |
| [PD-15](#pd-15) | D 端增长预算、抢占与恢复 | 部分实现 | 已通过增长预算单元用例、S11-01默认512及S11-03显式128真实准入/生成（用户回传） | 部分验收 | 01/03保留相同257输入/640输出与容量条件，按exact/top5接受；S11-07抢占/本地重算仍待验，不扩大为完整功能通过 |
| [S11-01](#s11-01) | 第11步：D容量不足时等待并恢复（默认增长预算） | 正式C++服务/原生KV与IPC；C++协调器采集候选，Python测试编排/比较 | 已通过（2026-11-30用户回传退出码0、1/1 PASS、exact/top5；非代理运行） | 验收成功 | 保留默认512预算、257输入/640输出及真实容量压力；预热与目标逐请求接受，合计1408输出Token含对照；历史FAIL与exact WARNING保留，不代表输出全部一致或性能验收 |
| [S11-02](#s11-02) | 第11步：P待交接KV积压形成背压并恢复 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传七项续验报告：PASS、exact；非代理运行） | 验收成功 | 待交接KV占用、容量等待及释放后恢复通过；130输出Token含实际生成及对照；不因同批S11-05失败撤回本项结论 |
| [S11-03](#s11-03) | 第11步：D显式增长预算改变准入结果 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传七项续验报告：PASS、exact/top5；非代理运行） | 验收成功 | 显式预算128与S11-01默认512证据对照，保留257输入/640输出，1408输出Token含对照；保留exact WARNING，不代表所有输出完全一致 |
| [S11-04](#s11-04) | 第11步：D容量等待期间取消 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传七项续验报告：PASS、exact；非代理运行） | 验收成功 | 等待后取消、释放及后续恢复通过；成功请求144输出Token含对照；不扩大为P等待取消或真实故障隔离 |
| [S11-05](#s11-05) | 第11步：P容量等待期间超时 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传103902Z续验PASS、exact；非代理运行） | 验收成功 | 12秒截止、真实容量不足、取消释放、恢复与输出对照按约定范围通过；18输出Token含占用/恢复及冷对照；历史FAIL保留，不因同批06失败撤回本项结论 |
| [S11-06](#s11-06) | 第11步：P压力下回收无引用前缀缓存 | 公共C++分页LRU已修复；Python测试编排/观测 | 已通过（2026-11-30用户回传133845Z续验PASS、exact；非代理运行） | 验收成功 | 原压力/LRU/释放/输出断言通过，48输出Token含对照；保留历史FAIL，不因同批07失败撤回本项结论，不扩大为D侧缓存或性能验收 |
| [S11-07](#s11-07) | 第11步：D生成中抢占、本地重算及继续输出 | C++协调器已补采样分数；Python比较已对齐vLLM完整返回集合 | 151305Z服务器单项复验FAIL；2026-12-01用户要求不再测试本项 | 未验收（停止复验） | 保留原FAIL与分歧证据；本轮不继续诊断或复验07，转为独立测试08；跳过不代表验收成功，完整返回集合与0.1规则保持 |
| [S11-08](#s11-08) | 第11步：容量压力下保护P→D在途KV | 正式C++服务/原生KV与IPC；Python测试编排/观测，CUDA辅助库保持末层拷贝在途 | 已通过（2026-12-01用户回传005941Z单项1/1 PASS、exact、execution_complete=true；非代理运行） | 验收成功 | GPU0 P/GPU2 D，TP1/Eager/pull；真实在途与P容量竞争、KV/读者保护、完成释放及等待恢复通过，130输出Token含对照；不代表性能验收，07仍停止复验 |
| [PD-16](#pd-16) | 多轮历史、本地 KV 优先复用 | 已接入 | 已通过（2026-11-30用户回传S10-01～S10-06 PASS、exact） | 部分验收 | 回传开关、三轮复用、本地优先、换P、修改历史和到期重算已按对应核心范围验收成功；其余配置与隔离范围待验 |
| [PD-17](#pd-17) | D→P 回传与 480 秒保留 | 已接入 | 已通过（2026-11-30用户回传S10-02～S10-08真实服务PASS、exact；非代理运行） | 部分验收 | 第10步约定的真实回传、默认480秒到期重算、在途到期保护及取消释放已验收成功；保留首次观测失败历史，其他并行/Graph配置与压力故障范围另行待验 |
| [S10-01](#s10-01) | 第10步：回传关闭时三轮对话及重算对照 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传PASS、exact；非代理运行） | 验收成功 | 完整历史随请求发送，远端复用为0；关闭P本地Prefix建立冷计算对照，每轮独立保存输入/输出 |
| [S10-02](#s10-02) | 第10步：回传开启后三轮真实D→P拉取 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传PASS、exact；非代理运行） | 验收成功 | P本地Prefix关闭；后两轮远端复用量大于0，与源KV有效范围及实际拷贝证据一致；未产生KV的输出Token不能计入复用 |
| [S10-03](#s10-03) | 第10步：本地前缀优先、仅拉取远端缺失部分 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传PASS、exact；非代理运行） | 验收成功 | 开启P本地Prefix，构造本地与远端均有有效复用的输入；两部分范围不重叠，余下输入正常计算 |
| [S10-04](#s10-04) | 第10步：下一轮切换P后继续复用上一轮D的KV | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传PASS、exact；非代理运行） | 验收成功 | 2P+1D，下一轮选另一冷P，旧D来源/会话匹配，真实拉取、生成及释放通过 |
| [S10-05](#s10-05) | 第10步：同会话修改历史后仅复用匹配前缀 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传PASS、exact；非代理运行） | 验收成功 | 保留会话ID、修改历史中段；复用不得越过首次不匹配位置，修改处及其后重算，输出与相同输入对照一致 |
| [S10-06](#s10-06) | 第10步：默认480秒到期后拒绝旧KV读取并重算 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传PASS、exact；非代理运行） | 验收成功 | 从D解码完成起记录实际时间；核查保留到期、不被心跳续期，关闭P本地Prefix验证到期后远端复用为0且正常重算 |
| [S10-07](#s10-07) | 第10步：D→P读取期间到期保护 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传复验PASS、exact；非代理运行） | 验收成功 | 前序层排空后在末层真实CUDA等待期间触发到期；拒绝新读取，源/目标保持占用，完成后安全解除；原观测失败保留 |
| [S10-08](#s10-08) | 第10步：D→P拉取期间取消与安全释放 | 正式C++路径；Python测试编排/观测 | 已通过（2026-11-30用户回传复验PASS、exact；非代理运行） | 验收成功 | 末层真实CUDA未完成时取消，未完成数据不记复用且取消请求不输出Token；排空后安全释放，后续请求与冷对照通过；原观测失败保留 |
| [S12-01](#s12-01) | 第12步：P原生worker异常退出 | 已接入；Python故障编排/核查，正式C++执行 | 已通过（2026-12-01用户回传PASS、exact；非代理运行） | 验收成功 | TP1/Eager/pull；真实Prefill期间worker退出、受影响请求有界失败、健康P副本继续服务通过；保留此前三次启动FAIL，不重跑 |
| [S12-02](#s12-02) | 第12步：D原生worker异常退出 | 已接入；Python故障编排/核查，正式C++执行 | 已通过（2026-12-01用户回传PASS、exact；非代理运行） | 验收成功 | TP1/Eager/pull；流式输出开始后worker退出，保留两次重试预算下明确失败且不拼接，健康D副本继续服务通过 |
| [S12-03](#s12-03) | 第12步：P服务带请求崩溃后同址重启 | 已接入；Python故障编排/核查，正式C++执行 | 已通过（2026-12-01用户回传PASS、exact；非代理运行） | 验收成功 | TP1/Eager/pull；旧请求终止、健康副本服务、新boot同址重建及新请求完成通过；旧配对/句柄不沿用 |
| [S12-04](#s12-04) | 第12步：D服务带请求崩溃后同址重启 | 已接入；Python故障编排/核查，正式C++执行 | 已通过（2026-12-01用户回传PASS、exact；非代理运行） | 验收成功 | TP1/Eager/pull；旧解码终止且不重试拼接、健康副本服务、新boot重建及新请求完成通过 |
| [S12-05](#s12-05) | 第12步：旧boot交接消息迟到 | 已接入；Python故障编排/核查，正式C++执行 | 已通过（2026-12-01用户回传PASS、exact；非代理运行） | 验收成功 | TP1/Eager/pull；重启后旧实例交接消息被正式身份检查拒绝，新任务状态与KV不被修改，恢复请求通过 |
| [S12-06](#s12-06) | 第12步：旧重试尝试完成通知迟到 | 已接入；Python故障编排/核查，正式C++执行 | 已通过（2026-12-01用户回传PASS、exact；非代理运行） | 验收成功 | TP1/Eager/push；响应开始前真实故障有界重试、重放旧完成通知不污染新尝试、客户端单次结果通过 |
| [S12-07](#s12-07) | 第12步：pull真实传输中断 | 已接入；Python故障编排/核查，正式C++/CUDA执行 | 已通过（2026-12-01用户回传PASS、exact；非代理运行） | 验收成功 | TP1/Eager/pull；末层真实拷贝未完成时终止D传输所有者，不完整KV不进入Decode，整对隔离重建及恢复通过；不代表双PD组持续服务 |
| [S12-08](#s12-08) | 第12步：push真实传输中断 | 已接入；Python故障编排/核查，正式C++/CUDA执行 | 已通过（2026-12-01用户回传PASS、exact；非代理运行） | 验收成功 | TP1/Eager/push；末层真实拷贝未完成时终止P传输所有者，不完整KV不进入Decode，整对隔离重建及恢复通过；不代表双PD组持续服务 |
| [S13-P01](#s13-performance) | 第13步：128输入/64输出，并发1端到端性能 | 可见性修正续验命令已准备；正式C++/CUDA路径 | 2026-12-01用户回传FAIL：输出异常、缺失或长度错误；尚无性能验收结果 | 未通过 | 已确认上一条命令错误限制单卡可见；原响应待核对。条件守卫通过后新目录恢复三卡可见、保持TP1与原断言；未收到续验结果 |
| [S13-P02](#s13-performance) | 第13步：128输入/64输出，并发4端到端性能 | 明文命令已准备；Python测量，正式C++/CUDA路径 | 未执行（首项FAIL后停止） | 未验收 | 每批4个相同请求；包含正式排队/调度，不将并发数当作实际原生batch |
| [S13-P03](#s13-performance) | 第13步：512输入/64输出，并发1端到端性能 | 明文命令已准备；Python测量，正式C++/CUDA路径 | 未执行（首项FAIL后停止） | 未验收 | 同一部署/语义，5轮；报告延迟、TTFT、ITL、吞吐与波动 |
| [S13-P04](#s13-performance) | 第13步：512输入/64输出，并发4端到端性能 | 明文命令已准备；Python测量，正式C++/CUDA路径 | 未执行（首项FAIL后停止） | 未验收 | 每端5轮，逐请求核查输出，记录整批完成耗时 |
| [S13-P05](#s13-performance) | 第13步：1024输入/64输出，并发1端到端性能 | 明文命令已准备；Python测量，正式C++/CUDA路径 | 未执行（首项FAIL后停止） | 未验收 | 不凭端到端延迟或异步API认定逐层GPU重叠 |
| [S13-P06](#s13-performance) | 第13步：1024输入/64输出，并发4端到端性能 | 明文命令已准备；Python测量，正式C++/CUDA路径 | 未执行（首项FAIL后停止） | 未验收 | PD GPU0+2对完整服务GPU1；倍率为部署延迟比，不能解释为等GPU数量收益 |
| [S13-T01](#s13-performance) | 第13步：逐层传输与计算的GPU时间线重叠证据 | 待准备独立时间线采集 | 未执行 | 未验收 | 与六项端到端性能分开；实际GPU区间相交、依赖和收益证据不能用异步调用替代 |
| [PD-18](#pd-18) | P 只交 KV，D 生成首 Token | 已接入 | 部分通过（TP1 首 Token / 输出 exact，含 Graph pull/push；见 PD-V06/V07/V10/V11/V12/V13/V14/V15） | 部分验收 | 补其他组合、EOS 停止及异常恢复输出 |
| [PD-19](#pd-19) | JSON 元数据、身份及布局握手 | 已接入 | 已通过（身份/元数据用例） | 部分验收 | 核对正式三条交接路径与布局复用 |
| [PD-20](#pd-20) | 独立 KV 交接模块与统一 API | 已接入 | 已通过（protocol / IPC 用例） | 部分验收 | 补两类执行后端的正式模型交接 |
| [PD-21](#pd-21) | 异步传输任务与通知 | 已接入 | 已通过（protocol / IPC 用例） | 部分验收 | 补真实服务多 rank 汇总与异常收尾 |
| [PD-22](#pd-22) | CUDA IPC 与 GPU 异步拷贝 | 已接入 | 已通过（IPC 24/24） | 部分验收 | 补真实模型交接与 D→P 集成验收 |
| [PD-23](#pd-23) | CPU 内存中转兜底 | 未实现 | 待验证 | 未验收 | 后续讨论启用策略与缓冲方案 |
| [PD-24](#pd-24) | 短 Prompt 推送与拉取时序 | 已接入 | 已通过（IPC push / pull 用例） | 部分验收 | 验服务级就绪顺序及容量等待 |
| [PD-25](#pd-25) | 长 Prompt 逐层传输 | 已接入 | 待验证 | 未验收 | 验阈值、Graph 同步及真实重叠 |
| [PD-26](#pd-26) | 推送与拉取的完成判断 | 已接入 | 已通过（缺层/完成用例） | 部分验收 | 补多 rank 通知与首 Token 联动验收 |
| [PD-27](#pd-27) | 统一入口、输出顺序与断连 | 已接入 | 已通过（Router 20/20；PD-V06/V07/V10/V11/V12/V13/V14/V15 输出 exact；PD-V08/V09 普通 TP1 与 PD-V64/V65 混合部署 push/pull 首输出后断连、释放且 retries=0） | 部分验收 | 补其他组合及重复消息 |
| [PD-28](#pd-28) | 交接状态机与 KV 占用管理 | 已接入 | 已通过（PD-V08/V09 普通 TP1、PD-V64/V65 混合部署；本机 V72～V75 普通 TP1↔TP2 共 28 项、V76～V79 普通 TP1↔DP2×TP1 共 44 项、V80/V81 Attention DP2/EP2→普通 TP1 共 22 项生命周期） | 部分验收 | V82/V83 各 11 项生命周期与 Graph 运行、E09 正常卸载补验均已通过；V84/V85 普通 TP1→TP1、V86/V87 TP1→TP2、V88/V89 TP2→TP1 D Graph 各 7 项，V90/V91 TP1→普通 DP2×TP1、V92/V93 普通 DP2×TP1→TP1、V94/V95 TP1→Attention DP2/EP2 D Graph 各 11 项均已通过；V96/V97 仅 P Prefix 开启、D Graph 与 V98/V99 仅 P Prefix 开启、双端 Eager 的 pull/push 各 9 项均由用户确认通过，四组合共 36 项；V100/V101 TP1→TP2、P Prefix/D Graph pull/push 各 9 项随后也由用户分别确认通过，V102/V103 同拓扑 P Prefix/D Eager pull/push 各 9 项也由用户分别确认通过，V104/V105 反向 TP2→TP1 P Prefix/D Graph pull/push 各 9 项也由用户分别确认通过，V106 同拓扑 P Prefix/D Eager pull 续验及 V107 push 各 9 项与运行/清理也已由用户分别明确确认通过，本机 V72～V107 累计 332 项；原 V106 启动失败与 V107 来源核查退出历史保留，完成不重跑；V108 TP1→DP2×TP1、P Prefix/D Graph pull 续验及 V109 同配置 push 各 15 项与运行/清理均已由用户明确确认通过，两方向共 30 项完成，本机 V72～V109 累计 362 项；原端口启动失败及退出码 1、来源核查退出历史保留；本批已交付用例完成；108 项 Graph 扩展批次全部完成（剩余 0 项）；其他 Prefix 配置、并发/在途取消、真实超时待展开，硬件受限组合留待后续 |
| [PD-29](#pd-29) | FlashInfer/CCCL 在 CUDA 12.6 的依赖构建 | 已接入（固定完整依赖） | 待验证（仅静态检查） | 未验收 | V100 服务器前台重新配置并构建四个目标 |
| [PD-30](#pd-30) | FT Marlin MoE 的 SM70 编译保护 | 已接入（调用处架构保护） | 待验证（仅静态检查） | 未验收 | V100 服务器继续构建四个原生目标 |
| [PD-31](#pd-31) | 连续 KV 的 CUDA 设备 UUID 查询兼容 | 已接入（复用设备属性查询） | 待验证（仅静态检查） | 未验收 | CUDA 12.6 服务器继续构建四个原生目标 |
| [PD-32](#pd-32) | 原生模型加载的固定权重配额修正 | 已接入（C++ 默认配额与诊断） | 部分通过（用户确认 TP1 完整服务已就绪） | 部分验收 | 补 EP 加载、显式配额拒绝；单请求输出见 PD-V05 |
| [PD-33](#pd-33) | Pull 长短 Prompt 接收流程统一 | 待讨论（未实施改造） | 未验证 | 未验收 | 讨论一次转交请求与来源 meta、按 KV 就绪拉取的统一流程 |
| [PD-34](#pd-34) | Router 同一服务 URL 更换实例身份时清理旧登记 | 已修复（正式C++ Router） | 已通过（2026-11-29用户回传15/15控制回归及C06_d/C06_p 2/2 PASS；总/C06退出码均0，无强杀/残留） | 验收成功 | 新PD核心产物复验目录20261129T154539Z_pd34_c06_retest_3fd9de53；真实请求共12次/96 Token，约定身份清理范围通过；原FAIL保留，不扩大为非空KV目录、生成准确性或性能验收 |
| [PD-34 控制回归](#pd-34-control) | 身份更名/重启、重复探测、冲突、迟到响应、注销、非法快照与迟到完成事件，共15项 | 正式C++ Router/Registry；Python HTTP测试桩 | 已通过（2026-11-29用户回传15/15 PASS报告；非代理执行） | 验收成功 | 仅控制及HTTP桩范围，不代表模型/KV验收；独立于第9步原28项，不重复执行 |
| [PD-35](#pd-35) | Pull 完整性校验与映射计算前移至读取占用之前 | 待实现（C++ 服务交接流程） | 未验证 | 未验收 | 拆分纯校验与任务提交；验证非法 meta 不申请占用、成功占用后才提交，以及失败回收与重复请求边界 |
| [PD-36](#pd-36) | P→D 前缀命中免重复传输（push/pull） | 待实现（C++ 缓存匹配/范围协商；CUDA C++ 拷贝） | 未验证 | 未验收 | D 复用本地有效前缀，双方按缺失范围生成传输任务；核验实际传输量、生成输出及缓存占用释放 |
| [PD-37](#pd-37) | Mooncake KV 传输后端接入 | 待实现（C++ 适配 Mooncake Transfer Engine；CUDA C++ 就绪同步） | 未验证 | 未验收 | 接入统一交接 API，保留 CUDA IPC 后端；分别核验 P→D push/pull、D→P pull 的支持能力及真实数据传输 |
| [PD-38](#pd-38) | Mooncake 传输级重试与失败收尾 | 待实现（Mooncake 底层重试；C++ 完成与资源管理） | 未验证 | 未验收 | 验证 RDMA 失败片段重试、次数/超时耗尽、取消及在途资源保护；与 PD-13 请求级重试分开验收 |
| [PD-39](#pd-39) | PD 单副本多请求连续批处理 | 待实现（C++ 批次调度/逐请求状态；CUDA C++ 批计算；Python 入口与测试） | 未验证 | 未验收 | 接入 P Prefill 与 D Decode 合批，验证同副本实际多请求计算、动态加入退出、输出及资源隔离；按后端/配置分别验收 |
| [PD-40](#pd-40) | 连续批处理下的 load 多请求统计与评分 | 待实现（C++ 状态计数与评分） | 未验证 | 未验收 | 基础分计入真实等待数和运行数，保留 KV 附加分；核验状态转换与副本选择，不能仅使用忙闲 0/1 |
| [PD-41](#pd-41) | 普通 TP 副本 KV 容量、准入与释放统一管理 | 待实现（C++ 副本预算/整组协调；CUDA C++ 完成同步） | 未验证 | 未验收 | 统一容量与请求记账，补整组分配失败回滚、释放确认及状态分歧拒绝；按普通 DP×TP、push/pull 分别验收 |
| [PD-42](#pd-42) | Router 请求模型名 HTTP 入口校验 | 已实现（Python 接口字段校验及错误响应） | 已通过（2026-12-01 代理本地 HTTP 适配回归 40/40，退出码 0；分词/生成/重试预算为替身） | 验收成功 | 本项仅验收入口模型字段及响应，不扩大为 C++ 路由、GPU 模型生成或多模型支持 |
| [PD-43](#pd-43) | P 源 KV 释放：登记核对前移 | 待实现（C++ 登记校验与释放控制） | 未验证 | 未验收 | 拆分纯校验与实际释放，按“先核对 KV 登记 → 检查释放条件 → 真正执行释放”执行；验证身份错误拒绝、在途保护及幂等释放 |

### TP

<a id="tp-checklist"></a>

详细范围见 [TP 功能实现清单](../docs/tp/IMPLEMENTATION_CHECKLIST.md)。
本节维护当前状态；本次仅记录需求，不代表运行时代码已实现或通过验收。

| 编号 | 事项 | 实现状态 | 验证状态 | 验收状态 | 下一步 |
| --- | --- | --- | --- | --- | --- |
| <a id="tp-01"></a>[TP-01](../docs/tp/IMPLEMENTATION_CHECKLIST.md#tp-01) | Embedding 词表分片、查表与合并 | 待实现 | 待验证 | 未验收 | 明确模型、后端和布局；实现局部查表/填零及 AllReduce SUM |
| <a id="tp-02"></a>[TP-02](../docs/tp/IMPLEMENTATION_CHECKLIST.md#tp-02) | 分片 Embedding 正式生成与 Graph 兼容 | 待实现 | 待验证 | 未验收 | TP-01 接入后，按后端对照完整词表路径验证生成与生命周期 |
| <a id="tp-03"></a>[TP-03](../docs/tp/IMPLEMENTATION_CHECKLIST.md#tp-03) | 分片 Embedding 显存与性能 | 待测量 | 待验证 | 未验收 | 功能通过后，对比显存、查表加通信及端到端性能 |

### Attention DP/EP

<a id="attention-dp-ep-checklist"></a>

详细功能清单见 [Attention DP/EP 功能实现清单](../docs/attention_dp_ep/IMPLEMENTATION_CHECKLIST.md)。
本节汇总编号、实现状态、验证状态、验收状态和下一步；具体功能范围在独立清单维护。
已有 PD 范围的验收继续保留在 PD 主表，不扩大为整个 Attention DP/EP 功能通过。

| 编号 | 事项 | 实现状态 | 验证状态 | 验收状态 | 下一步 |
| --- | --- | --- | --- | --- | --- |
| [EP-01](#ep-01) | 前缀缓存命中/未命中输出一致性 | 部分实现（前缀未修复） | 未通过 | 未通过 | 先讨论最小诊断，定位首差 |
| [EP-02](#ep-02) | 全链路批次不变性 | 部分实现（专家 GEMM） | 未通过 | 未通过 | 定位后逐步补齐，复验完整 Token |
| [EP-03](#ep-03) | 完整正确性与回归矩阵 | 部分实现（已有脚本） | 未通过（仅局部 PASS） | 未通过 | 修复后拆分 165 项矩阵，每脚本 ≤50 |
| [EP-04](#ep-04) | 服务与生命周期验收 | 部分实现（已有入口/测试） | 部分通过 | 未验收 | 核对 HTTP、取消、超时等缺项 |
| [EP-05](#ep-05) | 性能与最终交付 | 部分实现（已有报告入口） | 未通过（部分组 FAIL） | 未通过 | 补缺失报告，修复版本重新对比 |
| [EP-06](#ep-06) | HTTP、小模型、TP/DP、HF 回归 | 部分实现（已有脚本） | 部分通过 | 未验收 | 核对剩余分项报告并复验失败项 |
| [EP-07](#ep-07) | 性能与交付材料汇总 | 已实现（汇总入口） | 未通过（3 组 PASS / 4 组 FAIL） | 未通过 | 核对 2 组缺报及完整测量数值 |
| [EP-08](#ep-08) | Decode 分页容量边界用例修正 | 已实现（测试修正） | 部分通过（35 项 Python） | 未验收 | 服务器复跑 Eager/Graph 两批 |
| [EP-09](#ep-09) | 固定 Split-K 专家 GEMM 评估 | 未实现 | 待验证 | 未验收 | 先明确固定归约，再验不变性与性能 |
| [EP-10](#ep-10) | MoE 按目标 rank 按需分发与回收（Eager 通信正确性） | 待实现 | 待验证 | 未验收 | 设计目标 rank 打包、输入去重、反向映射及空闲 rank 协议 |
| [EP-11](#ep-11) | 按需分发的 CUDA Graph 与缓冲区生命周期 | 待实现 | 待验证 | 未验收 | 复用现有捕获/回放，验证动态路由、固定地址与资源复用 |
| [EP-12](#ep-12) | 按需分发的正式模型生成对照 | 待实现（验收入口待接入新后端） | 待验证 | 未验收 | 对照现有通信路径，按三级规则验证 Eager/Graph 和并发场景 |
| [EP-13](#ep-13) | 按需分发的通信量与端到端性能对比 | 待实现（测量入口待接入新后端） | 待验证 | 未验收 | 确认实际后端，分别测量传输量、打包/回收开销与整体收益 |
| [EP-14](#ep-14) | Prompt 最多 2048 Token 的硬限制 | 待处理（修改方案待定） | 已静态确认现有限制；修改未验证 | 未验收 | 讨论目标长度、改造范围与验收标准；本次仅记录 |
| [EP-15](#ep-15) | Prefill CUDA Graph 支持 | 待实现（方案待定） | 待验证 | 未验收 | 确定长度适配、捕获范围、回退策略及验收方案；本次仅记录 |
| [EP-16](#ep-16) | 混合 Prefill/Decode 轮次的 Graph 协商差异 | 待改进（方案待定） | 已核对当前策略及上游代码；改进待验证 | 未验收 | 结合 EP-15 讨论整组能力协商及回退条件；差异见独立功能清单，本次仅记录 |

### 模型初始化与权重加载

功能总入口见 [CPU 权重卸载功能清单](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md)。[第一部分](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md)记录初始化策略与用例，[第二部分](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#runtime)记录推理时的权重读取策略、Eager 基线与验收用例。4 × V100 16 GB 的模型准备、服务器执行顺序和容量专项见 [V100 功能测试计划](../docs/cpu_offload/V100_TEST_PLAN.md)。

| 编号 | 事项 | 实现状态 | 验证状态 | 验收状态 | 下一步 |
| --- | --- | --- | --- | --- | --- |
| <a id="load-01"></a>[LOAD-01](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#load-01) | 单卡初始化时多线程读取 safetensors 权重分片 | C++ 进程加载器按源文件轮流派发稠密权重 | [首轮](#load-v100-first)全卸载对照通过，[第三轮复测](#load-v100-real)部分卸载的单线程与四线程放置、摘要一致，跨分片读取重叠 6.470 ms | 验收成功 | 单卡进程后端，重叠记录仅证明读取并发 |
| <a id="load-02"></a>[LOAD-02](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#load-02) | CPU 权重卸载总开关 `--enable-cpu-weight-offload`，默认关闭 | 正式入口已接入 | [用户回传](#load-v100-first)单卡默认关闭及启用预算后的实际放置通过 | 验收成功 | 单卡进程后端开关对照完成 |
| <a id="load-03"></a>[LOAD-03](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#load-03) | CPU 权重卸载分组选层对齐 vLLM | C++ 已接入按组选择和本地清单 | [首轮](#load-v100-first)3/2 尾组检查通过，[第三轮](#load-v100-real)单卡及 TP4 的 4/1 默认、显式、4/2 与 4/4 清单通过 | 验收成功 | 限分组选层与实际放置，预取时序见 LOAD-20 |
| [LOAD-04](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#budget) | 每卡 CPU 常驻权重预算 | 已接入每 rank 完整张量预算 | [用户回传](#load-v100-first)单卡恰好达标、完整张量跨过预算、候选耗尽均通过 | 验收成功 | TP4 各 rank 分片预算见 LOAD-06 |
| [LOAD-05](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#filter) | 参数名筛选与本地卸载清单 | 已接入完整名称片段筛选 | [首轮](#load-v100-first)重叠名称、候选耗尽和无匹配通过，[第三轮](#load-v100-real)匹配充足时按预算停止通过 | 验收成功 | 真实 Qwen3-4B 按 Gate/Up 过滤，单卡选中 3 项、TP4 每 rank 11 项 |
| [LOAD-06](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#tp) | TP 各 rank 的 CPU 权重分片 | 已接入 TP 本地分片 | [用户回传](#load-v100-tp4)TP4 初始化 9/9，逐 rank 清单、分片内容、预算和放置通过 | 验收成功 | 仅涵盖初始化，分组推理另见 LOAD-20 |
| [LOAD-07](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#dp) | 普通 DP 各副本的 CPU 常驻权重 | 已接入独立进程 DP 副本 | [首轮](#load-v100-dp)副本生成通过，[第六轮](#load-v100-multi)DP4、DP2×TP2 放置 12/12 | 验收成功 | 含仅预算、预算加名称筛选和各副本分片逐字节对照 |
| [LOAD-08](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#attention-ep) | Attention DP/EP 各 rank 的 CPU 常驻权重 | 已接入 Qwen2 MoE Attention DP/EP | [首轮](#load-v100-tp4)E2 筛选通过，[第六轮](#load-v100-multi)EP4 放置 6/6，逐张量内容通过 | 验收成功 | 两层各 12 个专家，核对本地专家、复制权重和无匹配 rank |
| [LOAD-09](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-cpu) | 无磁盘层的 CPU 分页专家存储 | 已接入单卡 Qwen2 MoE 完整主机缓存 | [第四轮](#load-v100-paging)4 层共 16 行预算恰好足够，CPU 全行摘要通过，少 1 行拒绝 | 验收成功 | 限 4 层等价容量边界，原 2 层 8 行见 LOAD-09A |
| [LOAD-09A](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-cpu) | 两层 8 行无磁盘主机容量示例 | 沿用单卡专家分页 | [第五轮](#load-v100-limits)全显存基线、8 行成功和 7 行拒绝均通过 | 验收成功 | 两层各 4 行，单行 336 字节 |
| [LOAD-10](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-single-gpu) | 专家分页的单卡启动限制 | 入口和 worker 均校验本端拓扑 | [第四轮](#load-v100-paging)磁盘开关两侧的 TP、DP、PP、Attention DP、EP 分别拒绝，双卡 worker 读权重前拒绝，合法单卡启动通过 | 验收成功 | PP 通过配置字段校验，未启动 PP 服务 |
| [LOAD-11](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-disk) | 磁盘层开启时的初始专家放置 | 已接入专家磁盘层和部分主机驻留 | [第四轮](#load-v100-paging)CPU 全量和部分驻留时，初始内容、GPU 槽及完整磁盘字节均通过 | 验收成功 | 4 层，每层 4 个专家 |
| [LOAD-12](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#cache-restart) | 原模型重启复用专家磁盘缓存 | 已接入原子发布与重启恢复 | [第四轮](#load-v100-paging)同路径重启命中原缓存，未读源专家，恢复的全部 CPU 行摘要和生成均通过 | 验收成功 | 对照原始权重及全显存基线 |
| [LOAD-13](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#cache-stale) | 替换源权重后的专家缓存失效 | 已接入源文件版本校验 | [第四轮](#load-v100-paging)同路径替换首层 E2 后使用新缓存，CPU 中 E2 摘要、磁盘字节及新基线生成通过 | 验收成功 | 旧缓存保留且内容不变 |
| [LOAD-14](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#runtime) | 推理时读取 CPU 常驻权重（单卡、多卡并行及 PD 分离） | 已接入 Qwen 进程 Eager 和单卡稠密 Qwen3 线程 Eager | [单卡、TP4 和 EP4](#load-v100-tp4)、[普通 DP](#load-v100-dp)、[线程 Eager](#load-v100-batch-retry) 通过，[第六轮](#load-v100-multi)补齐三种四卡拓扑读取证据，[第七轮](#load-v100-pd-forward)两端实际前向与生成通过 | 验收成功 | 限已测 Eager 功能，显存边界见 LOAD-26～29 |
| [LOAD-15](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#pd-prefill-only) | PD 仅 P 开启专家分页 | 已接入按 P/D 各自配置启动 | [用户回传复测](#load-v100-pd-retry) P 单卡分页、D 双 rank 默认放置，两端就绪 | 验收成功 | 限两处代表权重，完整清单见 LOAD-17A |
| [LOAD-16](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#pd-decode-only) | PD 仅 D 开启分组卸载 | 已接入按 P/D 各自配置启动 | [用户回传复测](#load-v100-pd-retry) D 第 3 层 Attention 权重在 CPU，P 默认放置，两端就绪 | 验收成功 | 限两处代表权重，完整清单见 LOAD-17A |
| [LOAD-17](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#pd-mixed-modes) | P 按预算筛选专家，D 按组卸载 | 已接入 P/D 独立模式 | [用户回传复测](#load-v100-pd-retry) 第 0 层目标专家仅 P 卸载，第 3 层目标 Attention 仅 D 卸载 | 验收成功 | 限两处代表权重，完整清单见 LOAD-17A |
| [LOAD-17A](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#pd-offload) | PD 三种正常启动配置的完整权重清单 | 已支持按 rank 逐字节读回 | [第七轮](#load-v100-pd-forward)仅 P 分页、仅 D 分组、两端独立模式均通过 | 验收成功 | 每个 rank 135 个本地张量，含 D 双卡分片 |
| [LOAD-18](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#pd-missing-switch) | P 开启卸载时 D 缺少总开关 | 已接入服务本地开关校验 | [用户回传复测](#load-v100-pd-retry) D 因缺少总开关在读取权重前非零退出，未就绪 | 验收成功 | 限 D 显式传分组参数、仅 P 开启总开关 |
| [LOAD-19](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#pd-paging-topology) | PD 专家分页按开启端校验单卡限制 | 已接入服务本地拓扑校验 | [用户回传复测](#load-v100-pd-retry) P 单卡分页就绪，D 因 TP=2 在读取权重前拒绝分页 | 验收成功 | 与 LOAD-15 的 D 默认模式对照 |
| [LOAD-20](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#group-prefetch) | 分组默认预取、`--offload-prefetch-step` 步长和触发时机对齐 vLLM | 已接入按实际卸载层推进预取 | [第三轮](#load-v100-real)单卡及 TP4 的 36 层默认步长、显式 1/2 的顺序与地址及负步长拒绝通过 | 验收成功 | 36 层覆盖第 3、7、11 层和跨轮复用，步长 0 拒绝见首轮 |
| [LOAD-21](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#budget-uva) | 普通卸载显式指定 UVA 时的启动校验 | 已接入严格 UVA 设备及映射检查 | [用户回传](#load-v100-tp4)单卡及 TP4 的 UVA 读取、零 H2D 和 EP4 筛选生成通过，[第七轮](#load-v100-pd-forward)P/D 显式 UVA 直读通过 | 部分验收 | 补设备不支持或映射失败时的报错和非零退出码 |
| [LOAD-22](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#budget-copy) | 普通卸载显式指定 copy 后端 | 已接入按模块复制及回收 | [单卡与 TP4](#load-v100-capacity)、[DP4、DP2×TP2 和 EP4](#load-v100-multi)及 [P/D 两端](#load-v100-pd-forward)显式 copy 的内容、复制与生成通过 | 验收成功 | P、D 分别启用，Pull 和 Push 各 2 项 |
| [LOAD-23](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-gpu-capacity) | 单卡专家分页通过 `--paged-experts-num-resident` 自动或手动确定每层 GPU 槽位数 | 已接入按 KV 预留或手动槽数分配 | [第四轮](#load-v100-paging)默认与显式 auto、K=2/4/5、非法 K、磁盘上限和 KV 不足拒绝通过 | 验收成功 | top_k=2 验初始容量，top_k=1 验受限显存，其他边界见 LOAD-23A |
| [LOAD-23A](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-gpu-capacity) | top_k=2 的受限显存容量边界 | 按 KV 预留或固定槽数计算 | [第五轮复测](#load-v100-limits)空闲 4 槽、受限 2 槽和手动建槽后 KV 不足拒绝通过 | 验收成功 | 前向额外预留 352 MiB，仍不足以容纳第三槽 |
| [LOAD-24](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-gpu-initial-experts) | 单卡专家分页按编号填充 GPU 初始槽位 | 已接入按编号冷启动 | [第四轮](#load-v100-paging)反序分片，首次路由前逐层核对 K=2/4 的槽号、专家编号及完整权重摘要通过 | 验收成功 | 4 层，手动 K=5 截至 4 槽 |
| [LOAD-25](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-host-budget) | 普通路由 CPU 专家缓存总预算与每层容量 | 已接入显式预算和自动估算 | [第四轮](#load-v100-paging)四层 16/10/8/4 行显式预算、磁盘开关、现场自动估算和逐层内容通过 | 验收成功 | 限普通路由缩比，原始规模、容器边界和哈希路由见 LOAD-25A～C |
| [LOAD-25A](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-host-budget) | 每行 1 GiB 的四层显式 CPU 预算 | 普通路由已接入 | [第五轮](#load-v100-limits)1 GiB 精确预算计算 8/8，实测每行 1 GiB 减 256 字节，四档磁盘开关通过 | 验收成功 | 限 16/10/8/4 GiB 预算与可驻留行数，FP16 权重按实际字节核对 |
| [LOAD-25B](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-host-budget) | 容器可用量受限时的自动 CPU 预算 | 按主机和容器可用量取小值 | [第五轮](#load-v100-limits)容器快照及现场全量驻留通过 | 部分验收 | 真实 16/14 GiB 受限容器待验，当前 cgroup 只读 |
| [LOAD-25C](../docs/cpu_offload/INITIALIZATION_AND_TEST_CASES.md#paged-host-budget) | 前置哈希路由层的 CPU 预算 | 待接入 | 普通 Qwen2 MoE 不覆盖哈希路由 | 未验收 | 验半预算阈值和其余层的容量分配 |
| [LOAD-26](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#budget-copy-oom) | 普通卸载 copy 权重副本分配失败时上报 OOM | 已接入 CUDA 分配错误传播 | [第二轮](#load-v100-capacity)单卡及 TP4、[第六轮](#load-v100-multi)DP4、DP2×TP2、EP4 及[第八轮](#load-v100-pd-capacity) P/D 缩比验收成功，均在首次申请 768 MiB 副本时按预期 OOM。[第九轮](#load-v100-gib)用户回传单卡 6 GiB 副本首次申请整块时报告 OOM | 验收成功 | 单卡原始规模及多卡缩比，原始规模并行见 LOAD-26A |
| [LOAD-26A](#load-v100-gib) | 并行原始规模 6 GiB 副本的首次分配失败 | 目标 rank 可用 4 GiB | 并行仅有缩比记录 | 未验收 | 核对故障 rank、阶段与组回收 |
| [LOAD-27](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#budget-uva-capacity) | 显存容不下整块权重时通过 UVA 直读计算 | 已接入锁页主机地址映射 | [第二轮](#load-v100-capacity)单卡及 TP4、[第六轮](#load-v100-multi)DP4、DP2×TP2、EP4 及[第八轮](#load-v100-pd-capacity) P/D 缩比验收成功，受限 UVA 映射直读、零复制，生成 exact。[第九轮](#load-v100-gib)用户回传单卡 6 GiB 权重映射直读，无 GPU 副本，生成 exact | 验收成功 | 单卡原始规模及多卡缩比，原始规模并行见 LOAD-27A，显式启用失败见 LOAD-21 |
| [LOAD-27A](#load-v100-gib) | 并行原始规模 6 GiB 权重的 UVA 直读 | 目标 rank 可用 4 GiB | 并行仅有缩比记录 | 未验收 | 核对映射地址、零复制及生成 |
| [LOAD-28](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#group-prefetch-pool) | 分组预取按步长预分配 GPU 缓冲槽 | 已接入固定的逐布局槽位 | [第二轮](#load-v100-capacity)单卡及 TP4、[第六轮](#load-v100-multi)DP4、DP2×TP2、EP4 及[第八轮](#load-v100-pd-capacity) P/D 缩比验收成功，双槽空闲建池成功、受限建池按预期 OOM。[第九轮](#load-v100-gib)用户回传单卡每槽 3 GiB，空闲建双槽，受限建池拒绝 | 验收成功 | 单卡原始规模及多卡缩比，原始规模并行见 LOAD-28A |
| [LOAD-28A](#load-v100-gib) | 并行原始规模 3 GiB 双槽建池 | 目标 rank 可用 4 GiB | 并行仅有缩比记录 | 未验收 | 核对空闲建池和目标 rank 受限拒绝 |
| [LOAD-29](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#group-prefetch-reuse) | 分组预取跨层、跨轮复用固定 GPU 槽位 | 已接入复制流和读写事件 | [第二轮](#load-v100-capacity)单卡及 TP4、[第六轮](#load-v100-multi)DP4、DP2×TP2、EP4 及[第八轮](#load-v100-pd-capacity) P/D 缩比验收成功，受限单槽地址、复制顺序及生成通过。[第九轮](#load-v100-gib)用户回传单卡 3 GiB 单槽两轮复用，连续块逐字节通过，整层生成 exact | 验收成功 | 单卡原始规模及多卡缩比，原始规模并行见 LOAD-29A |
| [LOAD-29A](#load-v100-gib) | 并行原始规模 3 GiB 单槽复用 | 目标 rank 可用 4 GiB | 并行仅有缩比记录 | 未验收 | 核对逐层地址、内容与计算输出 |
| [LOAD-30](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#paged-gpu-replacement) | 专家分页在 GPU 槽位已满时原址换入 | 已接入保留本轮专家与 LRU 复用 | [第四轮](#load-v100-paging)B/C 路由保留 B，仅 C 覆盖槽 0。B/A/D 路由淘汰更久未用的 B，地址和内容通过 | 验收成功 | 受限显存下两槽，单行 384 MiB |
| [LOAD-31](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#paged-gpu-hit) | 无磁盘分页的 GPU 专家命中 | 已接入 GPU 命中直接计算 | [第四轮](#load-v100-paging)仅路由 B 时从槽 1 读取，实际 Gate/Up 和 Down 指针、摘要、零 H2D 及生成通过 | 验收成功 | 计算时剩余显存不足一个完整专家 |
| [LOAD-32](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#paged-waves) | 同批命中的专家数超过 GPU 槽数时分轮计算 | 已接入按专家槽数分轮执行 | [第四轮](#load-v100-paging)A/B/C/A 在两槽内分轮，逐 Token 路由索引、计算槽和合并后生成通过 | 验收成功 | 单卡 top_k=1，含同一专家多次选中 |
| [LOAD-33](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#paged-host-hit) | 磁盘分页的 CPU 缓存命中 | 已接入 CPU 命中换入 | [第四轮](#load-v100-paging)C 命中 CPU 既有槽，零补读，复制源、目的、权重内容及生成均通过 | 验收成功 | 单卡普通路由、磁盘分页、两槽 |
| [LOAD-34](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#paged-host-replace) | 磁盘分页双未命中时按 LRU 复用 CPU 满槽 | 已接入按需补读及 CPU LRU | [第四轮](#load-v100-paging)先选 C、D 再选 E。E 读入 C 原槽后上传，保留 D，再选 E 无补读或 H2D | 验收成功 | CPU 和 GPU 各两槽，逐步对照地址与完整内容 |
| [LOAD-35](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#batch-weight-reuse) | 普通 copy 与分组预取在同一批内共用稠密层 GPU 权重副本 | 单卡稠密 Qwen3 批量 Eager 已接入 | [用户回传](#load-v100-batch-retry) Qwen3-0.6B，生成与搬运复测 12/12，目标权重 12 MiB | 验收成功 | 限 V100 功能计划的批内复用，清单中 1 GiB 权重规模见 LOAD-35A |
| [LOAD-35A](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#batch-weight-reuse) | 批内复用清单中的 1 GiB 单张量规模 | 沿用单卡线程 Eager | [第八轮](#load-v100-pd-capacity)用户回传复测 12/12，54 条生成 exact | 验收成功 | copy 与预取各自实测 Decode 1/8 GiB、Prefill 1/4 GiB |
| [LOAD-36](../docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md#weight-transfer-speed) | 加速 CPU 权重读取与 GPU 权重卸载 | 待讨论 | 未验证 | 未验收 | 明确哪些 GPU 副本可直接释放、哪些权重需回传，讨论如何减少传输量和计算等待，按 Prefill、Decode 比较收益 |
| [LOAD-V01](#load-v100-first) | V100 初始化检查器与进程 worker 构建 | C++ / CUDA，CUDA 12.6、SM70 | 用户回传构建成功，worker 加载 CUDA 12 版 NCCL | 验收成功 | 推理阶段构建见 LOAD-V04 |
| [LOAD-V02](#load-v100-first) | CPU 卸载命令行配置校验 | Python 正式解析器 | 用户回传首轮总退出码 0，按串行命令确认 23 项通过 | 验收成功 | 仅涵盖参数解析及拒绝逻辑 |
| [LOAD-V03](#load-v100-first) | V100 单卡稠密 Qwen3 初始化放置回归 | 进程后端，FP16 双分片小模型 | 用户回传 GPU 0 汇总 PASS，9/9，总退出码 0 | 验收成功 | 四卡放置见 LOAD-06 |
| [LOAD-V04](#load-v100-tp4) | V100 进程 TP 和 MoE 生成器构建 | C++ / CUDA | 用户回传两个生成器均链接成功 | 验收成功 | 仅涵盖构建 |
| [LOAD-V05](#load-v100-tp4) | V100 进程 Eager 卸载回归 | 小型 Qwen3 和 Qwen2 MoE | 用户回传原始 23/25，TP4 两项按 rank 复核 2/2，合计 25/25 | 验收成功 | 仅计本组 25 项，复核不重复计数 |
| [LOAD-V06](#load-v100-tp4) | 多 rank 预取事件解析 | Python 按记录识别 rank、槽号和地址 | 本地合成日志 34/34，复现原报告两条错序，22 项错误输入均被拒绝 | 验收成功 | 只覆盖解析器，GPU 结果见 LOAD-V05 |
| [LOAD-V07](#load-v100-dp) | V100 普通 DP 测试的 Python 分词依赖 | 测试脚本生成本地词表和小模型 | 用户回传 `tokenizers` 0.22.1 和 `transformers` 4.57.3 导入成功，DP 测试通过 | 验收成功 | 依赖放在 `/workspace/v100-setup/dp-deps/lib` |
| [LOAD-V08](#load-v100-dp) | V100 普通 DP 与混合 DP/TP 卸载回归 | DP4、DP2×TP2 各测基线、copy、UVA、预取 | 用户回传汇总 PASS，8/8，退出码 0 | 验收成功 | 限合成稠密模型，额外初始化取证见 LOAD-07 |
| [LOAD-V09](#load-v100-model) | V100 批内复用测试的 Qwen3-0.6B 模型准备 | 官方未量化权重、分词器及配置 | 用户回传 7/7 文件校验通过，权重和分词器已补齐标准文件名 | 验收成功 | 仅涵盖模型准备，真实模型生成与批内复用见 LOAD-35 |
| [LOAD-V10](#load-v100-batch) | V100 线程推理库构建及加载 | C++ / CUDA，SM70 | 用户回传首轮编译通过，两个 Python 入口加载同一 CUDA 库，[复测](#load-v100-batch-retry)增量构建及加载检查通过 | 验收成功 | 生成与搬运复测见 LOAD-V14 |
| [LOAD-V11](#load-v100-batch-retry) | 线程全显存基线返回完整 logits 时的零温度贪心选择 | C++ 全词表采样已修改 | 用户回传复测 12/12，包含 4 个基线的逐步贪心校验 | 验收成功 | 限该模型与本组输入，首轮失败证据[保留](#load-v100-batch) |
| [LOAD-V12](#load-v100-batch) | 单卡批内复用的目标权重搬运量 | copy 与分组预取各 4 种形状 | 用户回传原日志复核 8/8，字节数与前向次数均匹配 | 验收成功 | 仅计目标权重，不计为 8 个完整用例通过 |
| [LOAD-V13](#load-v100-batch) | 批内复用报告区分基线失效、生成异常、搬运失败 | Python 分开取证，失败返回非零 | 本地合成报告逻辑检查 36/36 | 验收成功 | 仅检查报告逻辑，不计入 91 项服务器用例 |
| [LOAD-V14](#load-v100-batch-retry) | V100 真实模型单卡批内复用回归 | Qwen3-0.6B，FP16，线程 Eager | 用户回传汇总 PASS，12/12，退出码 0 | 验收成功 | 全显存、copy、预取各 4 项，首轮与复测不重复计数 |
| [LOAD-V15](../docs/cpu_offload/V100_TEST_PLAN.md#现有脚本与执行顺序) | 4 × V100 首轮功能测试计划 | 7 组运行，按用例去重 | 用户回传累计 **91/91 通过**，参数 23、初始化 18、TP/EP 等推理 25、DP 8、批内复用 12、[PD 启动隔离 5](#load-v100-pd-retry) | 验收成功 | 按各阶段实际版本汇总，复核与复测不重复计数 |
| [LOAD-V16](#load-v100-pd) | V100 进程 PD 扩展构建及加载 | C++ / CUDA，SM70 | 用户回传 worker、生成器及 PD 扩展构建通过，Python 实际加载指定构建目录的扩展 | 验收成功 | 仅涵盖构建与加载 |
| [LOAD-V17](#load-v100-pd) | PD 启动健康探测 | Python 使用正式控制客户端 | 本地 P/D 回环 HTTP 接口及错误分支通过 | 验收成功 | 仅限探测逻辑，未在本地启动原生模型 |
| [LOAD-V18](#load-v100-pd) | 进程会话启动和卸载的 KV 页池校验 | Python 区分预留容量与页面占用 | 本地合成状态复现旧错误，空池就绪、占用拒绝和卸载残留检查通过 | 验收成功 | 仅限状态校验，V100 专家分页见 LOAD-15、19 |
| [LOAD-V19](#load-v100-capacity) | 第二轮单卡显存边界 | 正式进程 Eager，合成 FP16 Qwen3 | 用户回传模块 5/5、预取复测 5/5，共 **10/10** | 验收成功 | 仅限第二轮缩比配置 |
| [LOAD-V20](#load-v100-capacity) | 第二轮 TP4 显存边界 | 正式进程 Eager，仅 rank 0 限制显存 | 用户回传模块 5/5、预取复测 5/5，共 **10/10** | 验收成功 | 仅限第二轮缩比配置，复测不重复计数 |
| [LOAD-V21](#load-v100-real) | 第三轮 Qwen3-4B 模型准备 | 原版三分片和 tokenizer | 用户回传迁移或下载命令退出 0，文件校验通过 | 验收成功 | 目录 `/home/models/Qwen3-4B/` |
| [LOAD-V22](#load-v100-real) | 第三轮 Qwen3-4B 单卡推理 | 进程 FP16 Eager | 用户回传复测 **9/9**，18 条请求均 exact，四线程跨分片读取通过 | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V23](#load-v100-real) | 第三轮 Qwen3-4B TP4 推理 | 进程 FP16 Eager | 用户回传复测 **9/9**，18 条请求均 exact，逐 rank 证据通过 | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V24](#load-v100-real) | 预取负步长启动拒绝 | 正式配置解析 | 用户回传复测 **1/1**，负步长 -1 在读权重前被拒绝 | 验收成功 | 独立计 1 项 |
| [LOAD-V25](#load-v100-paging) | 第四轮分页配置拒绝 | Python 参数校验与双卡 worker | 用户回传 **15/15** | 验收成功 | 13 项配置校验，2 项双卡 worker 拒绝 |
| [LOAD-V26](#load-v100-paging) | 第四轮四层容量及缓存初始化 | 反序 FP16 权重、逐槽摘要和磁盘字节 | 用户回传 **21/21** | 验收成功 | 14 项生成，7 项预期拒绝 |
| [LOAD-V27](#load-v100-paging) | 第四轮磁盘换入与 CPU 淘汰 | 两层六专家定向路由 | 用户回传 **2/2** | 验收成功 | 含全显存对照，10 条生成记录 |
| [LOAD-V28](#load-v100-paging) | 第四轮受限显存下的 GPU 槽位复用 | 单层四专家，384 MiB 每行 | 用户回传 **7/7** | 验收成功 | 空闲 4 槽，受限 2 槽，含 KV 不足拒绝 |
| [LOAD-V29](#load-v100-limits) | 第五轮精确 1 GiB 行的显式预算 | 独立 C++ 预算程序 | 用户回传复测 **8/8** | 验收成功 | 精确行大小，独立验证容量计算 |
| [LOAD-V30](#load-v100-limits) | 第五轮自动预算和信息缺失 | C++ 读取隔离的主机和容器文件快照 | 用户回传复测 **11/11** | 验收成功 | 根组快照只读取一次，真实受限容器另验 |
| [LOAD-V31](#load-v100-limits) | 第五轮两层 8 行主机容量 | 单卡进程 Eager | 用户回传 **3/3** | 验收成功 | 两层 8 行含全显存对照 |
| [LOAD-V32](#load-v100-limits) | 第五轮 top_k=2 受限显存 | 单卡进程 Eager | 用户回传复测 **7/7**，6 条生成均 exact | 验收成功 | 空闲和双槽配置均通过，手动 K 后 KV 不足按预期拒绝 |
| [LOAD-V33](#load-v100-limits) | 第五轮大专家显式预算 | 四卡 EP 对照与单卡分页 | 用户回传 **9/9** | 验收成功 | 含 EP4 全显存基线，显式四档预算，专家行比 1 GiB 小 256 字节 |
| [LOAD-V34](#load-v100-limits) | 第五轮现场自动预算 | 单卡磁盘分页 | 用户回传 **1/1**，实际缓存每层 4 行 | 验收成功 | 本次容器剩余额度足以全驻留 |
| [LOAD-V35](#load-v100-multi) | 第六轮 DP4 权重放置 | 逐分片内容、预算筛选与实际读写 | 用户回传 **6/6** | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V36](#load-v100-multi) | 第六轮 DP4 模块显存边界 | copy 副本 OOM 与 UVA 直读 | 用户回传 **5/5** | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V37](#load-v100-multi) | 第六轮 DP4 预取池显存边界 | 双槽 OOM 与单槽复用 | 用户回传 **5/5** | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V38](#load-v100-multi) | 第六轮 DP2×TP2 权重放置 | 逐分片内容、预算筛选与实际读写 | 用户回传 **6/6** | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V39](#load-v100-multi) | 第六轮 DP2×TP2 模块显存边界 | copy 副本 OOM 与 UVA 直读 | 用户回传 **5/5** | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V40](#load-v100-multi) | 第六轮 DP2×TP2 预取池显存边界 | 双槽 OOM 与单槽复用 | 用户回传 **5/5** | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V41](#load-v100-multi) | 第六轮 Attention DP4×EP4 权重放置 | 逐分片内容、预算筛选与实际读写 | 用户回传 **6/6** | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V42](#load-v100-multi) | 第六轮 Attention DP4×EP4 模块显存边界 | copy 副本 OOM 与 UVA 直读 | 用户回传 **5/5** | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V43](#load-v100-multi) | 第六轮 Attention DP4×EP4 预取池显存边界 | 双槽 OOM 与单槽复用 | 用户回传 **5/5** | 验收成功 | 含同拓扑全显存基线 |
| [LOAD-V44](#load-v100-pd-forward) | 第七轮 全显存 P/D 基线 | D 单卡与双卡 | 用户回传 **4/4** | 验收成功 | Pull 与 Push 各 2 项 |
| [LOAD-V45](#load-v100-pd-forward) | 第七轮 分组预取 | 仅 P 或仅 D 开启 | 用户回传 **4/4** | 验收成功 | Pull 与 Push 各 2 项 |
| [LOAD-V46](#load-v100-pd-forward) | 第七轮 两端独立策略 | P 仅专家，D 仅第 3 层 | 用户回传 **2/2** | 验收成功 | Pull 与 Push 各 1 项 |
| [LOAD-V47](#load-v100-pd-forward) | 第七轮 显式 copy | P 与 D 分开核对副本 | 用户回传 **4/4** | 验收成功 | Pull 与 Push 各 2 项 |
| [LOAD-V48](#load-v100-pd-forward) | 第七轮 显式 UVA | P 与 D 分开核对映射直读 | 用户回传 **4/4** | 验收成功 | Pull 与 Push 各 2 项 |
| [LOAD-V49](#load-v100-pd-forward) | 第七轮 专家分页 | P 分页时 D 单卡或双卡，D 分页时单卡 | 用户回传 **6/6** | 验收成功 | Pull 与 Push 各 3 项 |
| [LOAD-V50](#load-v100-pd-capacity) | 第八轮 线程全显存基线 | 两层 FP16 Qwen3 | 用户回传复测 **4/4** | 验收成功 | 四种输入的生成自检 |
| [LOAD-V51](#load-v100-pd-capacity) | 第八轮 线程 copy 批内复用 | 1 GiB 融合权重 | 用户回传复测 **4/4** | 验收成功 | 核对 1、8、1、4 GiB |
| [LOAD-V52](#load-v100-pd-capacity) | 第八轮 线程预取批内复用 | 两层交替复用同址单槽 | 用户回传复测 **4/4** | 验收成功 | 核对 1、8、1、4 GiB |
| [LOAD-V53](#load-v100-pd-capacity) | 第八轮 P/D 全显存基线 | 两种模型 × 两个方向 | 用户回传复测 **4/4** | 验收成功 | 生成、权重摘要及 KV 交接 |
| [LOAD-V54](#load-v100-pd-capacity) | 第八轮 P/D 空闲 copy | P 与 D 分开校准 | 用户回传复测 **4/4** | 验收成功 | 核对首次及逐步复制 |
| [LOAD-V55](#load-v100-pd-capacity) | 第八轮 P/D 受限 copy | 目标 768 MiB | 用户回传复测 **4/4** | 验收成功 | 首次申请副本时 OOM |
| [LOAD-V56](#load-v100-pd-capacity) | 第八轮 P/D 空闲 UVA | P 与 D 分开校准 | 用户回传复测 **4/4** | 验收成功 | 核对映射地址与读取 |
| [LOAD-V57](#load-v100-pd-capacity) | 第八轮 P/D 受限 UVA | 可用显存小于目标副本 | 用户回传复测 **4/4** | 验收成功 | 映射直读与生成 |
| [LOAD-V58](#load-v100-pd-capacity) | 第八轮 P/D 空闲双槽 | P 与 D 分开校准 | 用户回传复测 **4/4** | 验收成功 | 两槽分配与生成 |
| [LOAD-V59](#load-v100-pd-capacity) | 第八轮 P/D 受限双槽 | 可用显存仅够单槽 | 用户回传复测 **4/4** | 验收成功 | 初始化建池时 OOM |
| [LOAD-V60](#load-v100-pd-capacity) | 第八轮 P/D 空闲单槽 | P 与 D 分开校准 | 用户回传复测 **4/4** | 验收成功 | 两层交替读取与生成 |
| [LOAD-V61](#load-v100-pd-capacity) | 第八轮 P/D 受限单槽 | 可用显存仅够单槽 | 用户回传复测 **4/4** | 验收成功 | 同一槽位交替读取与生成 |
| [LOAD-V62](#load-v100-gib) | 第九轮 命令行上限拒绝 | 零、负数及 uint64 溢出 | 用户回传 **3/3** | 验收成功 | 启动 worker 前拒绝 |
| [LOAD-V63](#load-v100-gib) | 第九轮 源张量读取上限 | 默认 1 GiB 和 6 GiB 少一字节 | 用户回传 **2/2** | 验收成功 | 加载期拒绝，不读权重，不生成 |
| [LOAD-V64](#load-v100-gib) | 第九轮 进程全显存基线 | 两种合成 FP16 Qwen3 | 用户回传 **2/2** | 验收成功 | 权重摘要及生成自检 |
| [LOAD-V65](#load-v100-gib) | 第九轮 空闲 copy | 6 GiB 融合权重 | 用户回传 **1/1** | 验收成功 | 逐次申请、复制、计算及生成对照 |
| [LOAD-V66](#load-v100-gib) | 第九轮 受限 copy | 6 GiB 副本对 4 GiB 余量 | 用户回传 **1/1** | 验收成功 | 首次申请整块副本时报 OOM |
| [LOAD-V67](#load-v100-gib) | 第九轮 UVA 直读 | 空闲和受限各一次 | 用户回传 **2/2** | 验收成功 | 映射同址、无副本、生成对照 |
| [LOAD-V68](#load-v100-gib) | 第九轮 整层双槽建池 | 每层合计 3 GiB | 用户回传 **2/2** | 验收成功 | 空闲生成，受限建池 OOM |
| [LOAD-V69](#load-v100-gib) | 第九轮 整层单槽复用 | 每层合计 3 GiB | 用户回传 **2/2** | 验收成功 | 空闲和受限均检查地址、顺序及生成 |
| [LOAD-V70](#load-v100-gib) | 第九轮 连续双槽建池 | 第 3、7 层各一块 3 GiB 权重 | 用户回传 **2/2** | 验收成功 | 空闲检查两槽内容和计算，受限建池 OOM |
| [LOAD-V71](#load-v100-gib) | 第九轮 连续单槽复用 | 第 3、7 层跨两轮同址复用 | 用户回传 **2/2** | 验收成功 | 空闲和受限均逐字节检查并核对矩阵输出 |

<a id="load-v100-gib"></a>

**2026-12-13，第九轮单卡原始容量。** 用户回传 V100 服务器 `3859b120b668754172c74487cdc9adb90c23daa1`，
[第九轮测试计划](../docs/cpu_offload/V100_TEST_PLAN.md#第九轮单卡大张量)共 **19/19**，退出码 0。
报告为 `test/distributed/results/20261213T042416Z_offload_round9_6a15a7e3/20261213T042424Z_offload_gib_c1ff5ba0/summary.json`。
仅使用逻辑卡 0，固定种子合成 FP16 Qwen3。六个受限用例均实测 4295229440 字节可用，约 4 GiB。

- 上限拒绝 5 项。零、负数及溢出在启动前拒绝。默认上限和比 6 GiB 少一字节的上限在加载阶段拒绝。
- 正式 Eager 生成入口 10 项。8 条生成均为 exact，含 2 条全显存基线自检和 6 条卸载对照。
  另 2 项分别在申请 6442450944 字节 copy 副本和建立两个整层槽时按预期 OOM，未生成 Token，worker 已回收。
  受限 UVA 直读没有创建 GPU 权重副本。每层合计 3221225472 字节的单槽在两层间交替使用，完成生成。
- 独立连续槽 4 项。第 3、7 层各一块连续 3 GiB 权重。受限双槽在建池时按预期 OOM。
  空闲双槽、空闲单槽、受限单槽各跑两轮，分别读回并逐字节核对 12 GiB。
  每项 786432 个 FP32 输出均为 PASS，超差元素数均为 0。此组未计入生成对照。

九轮按各自实测版本累计 **353 项通过**（91 + 20 + 19 + 45 + 39 + 48 + 24 + 48 + 19），不重复计入复测或请求数。
并行缩比记录分别见[第二轮](#load-v100-capacity)、[第六轮](#load-v100-multi)和[第八轮](#load-v100-pd-capacity)。
LOAD-26A～29A 单列相同字节数下的并行范围。显式 UVA 映射失败、真实受限容器和前置哈希路由分别见 LOAD-21、25B、25C。

<a id="load-v100-pd-capacity"></a>

**2026-12-13，第八轮服务器复测。** 用户回传四卡 V100 服务器 `4dc00bd53d0afe1f028279ce788b16e1be4a19c6`，
两个脚本共 **48/48**，退出码 0。复测目录为 `test/distributed/results/20261213T034725Z_offload_round8_retry_d24cd811`。

- 单卡线程报告 `20261213T034729Z_offload_batch_ab185980/summary.json` 为 **12/12**，含 4 项全显存基线。
  54 条生成均为 exact。copy 和单槽预取分别实测第 0 层 Gate/Up 权重的消费量。
  8 请求 Decode 合批 1073741824 字节、串行 8589934592 字节。1024 Token Prefill 整块 1073741824 字节、
  四块 4294967296 字节。每份目标权重恰为 1 GiB，保留空 EOS 列表。
- P/D 报告 `20261213T034936Z_offload_pd_capacity_8fa75985/summary.json` 为 **36/36**，Pull、Push 各 18 项。
  28 条生成均为 exact，包含 4 项全显存基线。单 KV 头传输 1024、2048 字节各 14 次。
  另外 8 项为预期 OOM，未产生 Token。两组共 82 条生成记录，含 22 条基线自检及 60 条卸载对照。
- 模块受限时首个实测值为 604241920 字节，放不下 805306368 字节副本。4 项 UVA 直读通过。
  4 项 copy 均在整块副本申请时失败，HTTP 503，故障服务在途请求数归零，服务退出且 worker 已回收。
- 预取按新配置复测。实测建池前 2214854656 字节，每槽 1213219072 字节，单槽可用，双槽需 2426438144 字节。
  4 项单槽复用与生成通过，4 项双槽按预期在建池前拒绝。旧配置下 D 端的 KV OOM 证据保留，未在原压力点复验。

八轮按各自实际版本累计 **334 项通过**（91 + 20 + 19 + 45 + 39 + 48 + 24 + 48），复测与逐请求对照不重复计数。
LOAD-26～29 的缩比功能已覆盖 P/D 两端，单卡原始容量见[第九轮](#load-v100-gib)。

**2026-12-13，第八轮首跑。** 用户回传服务器 `cd72ef81` 四卡空闲、磁盘可用 22 GiB。
按[第八轮方案](../docs/cpu_offload/V100_TEST_PLAN.md#第八轮-pd-显存压力与批内复用)串行执行线程 12 项和 P/D 36 项。
用户回传服务器 `b8e90e355f0d71f61d9109e0b2415671a5600e7c` 首跑 **31/48**，退出码 1。
原始目录为 `test/distributed/results/20261213T025728Z_offload_round8_c87b2189`。

- `20261213T025734Z_offload_batch_73cba905` 为 1/12，出现段错误、CUDA 700 和无效输出。
  空 EOS 列表让单值编号缺少初始化，旧掩码缺少下标检查。保留原模型配置复测。
- `20261213T025931Z_offload_pd_capacity_d1617544` 为 30/36，26 条生成 exact。
  4 条 copy 预期 OOM 均命中 805306368 字节副本申请失败，但服务在进程组回收后仍向其发送结束指令，关闭超时。
  2 条 D 端单槽用例建池后出现 FT paged cache OOM，建池前实测 1107558400 字节，每槽 609239296 字节。
  复测扩大预取权重与显存预算，仍要求只能容纳一个槽。原始 6 GiB 副本与 3 GiB 单槽另验。

<a id="load-v100-pd-forward"></a>

**2026-12-13，第七轮服务器验收。** 用户回传四卡 V100 的 P2P 读写检查通过。
服务器从 `3b9acf1d` 更新到 `cd72ef81ba12a60ef91a809e8a62b52b2ad226bb`，按[第七轮方案](../docs/cpu_offload/V100_TEST_PLAN.md#第七轮-pd-分离推理)
运行正式 P/D 服务，汇总 **PASS 24/24**，退出码 0。用户回传报告位置为
`test/distributed/results/20261213T023902Z_offload_round7_3d2feed3/20261213T023906Z_offload_pd_forward_e1dd01dc/summary.json`。

- Pull 和 Push 各 12 项，每个方向 P TP1 → D TP1 通过 10 项，P TP1 → D TP2 通过 2 项。
  核对两端每个 rank 的 135 个本地张量位置与内容，包含仅 P 分页、仅 D 分组和 P 筛选专家且 D 分组三种启动配置。
- 48 条请求均为 exact，含 8 条全显存基线自检及 40 条卸载对照。每条请求生成 4 个 Token，
  检查 D 端原生候选、实际前向读取、交接 ID、物理设备、KV 头范围和释放。各服务的 worker 回收检查通过。
- 每个提示 Token 对应 6 层 × 2 份 K/V × 1 个 KV 头 × 4 个 FP16 元素，共 96 字节。
  4、6 Token 提示在 D 单卡分别传输 384、576 字节，各 20 次。D 双卡复制同一个 KV 头，
  分别传输 768、1152 字节，各 4 次。

七轮按各自实际版本累计 262 + 24 = **286 项通过**，请求数量和复测不重复计入。
第七轮覆盖 LOAD-14、17A、22 的 P/D 功能。P/D 显存压力见[第八轮](#load-v100-pd-capacity)，原始张量规模、UVA 启动拒绝与性能另验。

<a id="load-v100-multi"></a>

**2026-12-13，第六轮服务器验收。** 用户回传四张 V100 各空闲 16145 MiB，磁盘余量 29 GB。
服务器从 `ec7db5a3` 更新至 `3b9acf1d0076299b6dcc6d8e538b3da3bf9e1619`，按[第六轮方案](../docs/cpu_offload/V100_TEST_PLAN.md#第六轮四卡副本和显存边界)
执行，汇总 **PASS 48/48**，退出码 0。用户回传报告位置为
`test/distributed/results/20261213T020841Z_offload_round6_c5c1909e/20261213T020848Z_offload_multi_2ca4d00b/summary.json`。

- DP4、DP2×TP2、Attention DP4×EP4 各 16 项，分别为权重放置 6 项、模块显存边界 5 项、预取池显存边界 5 项。
  小模型按实际存储逐字节核对，EP 每层本地专家分别为 0/4/8、1/5/9、2/6/10、3/7/11。大模型采用同拓扑全显存分片摘要对照。
- 42 项完成生成，140 条请求均为 exact，含 30 条基线自检和 110 条卸载对照。
  6 项为预期 OOM，每种拓扑各有一次 copy 副本分配失败、一次预取双槽建池失败。
- 只限制逻辑 GPU 0。三种拓扑的 copy 与 UVA 均实测可用 604241920 字节，低于 768 MiB 整块副本。
  双槽和单槽建池前均有 1107558400 字节可用，单槽跨层、跨轮复用成功。未改变容器内存限制。

六轮按各自实际版本累计 91 + 20 + 19 + 45 + 39 + 48 = **262 项通过**，复测不重复计入。
本轮覆盖 LOAD-07、08 和 LOAD-14、22、26～29 的 DP 与 EP 范围。P/D 分端前向和原始规模仍按主表单独验收。

<a id="load-v100-limits"></a>

**2026-12-13，第五轮准备。** 用户回传服务器 `fc7d9d1a`，四卡各空闲 16145 MiB，磁盘余量 45 GB。
cgroup v2 只读，内存上限 91630862336 字节。按[第五轮方案](../docs/cpu_offload/V100_TEST_PLAN.md#第五轮专家分页容量边界)
分别记录精确预算计算、真实模型和容器现场读数。14/16 GiB 边界用隔离文件快照，未修改服务器限制。

**用户回传初测 cacc2138。** 服务器报告目录
`20261213T013335Z_offload_round5_c9a38331/20261213T013354Z_offload_limits_5dea878d/`。
36/39，退出码 1。预算 19/19，小模型 3/3，大专家 10/10，受限显存组 4/7，已完成的 11 条生成均为 exact。
大专家显式 16 GiB 每层 4 行，磁盘开启时 10 和 8 GiB 每层 2 行，4 GiB 不能保留两个 GPU 槽。
现场自动模式读取主机可用量 97916239872 字节，容器剩余 51879542784 字节，足以全驻留。
根组路径带尾斜杠导致同一容器读数出现两次，改为根组只读取一次，使用隔离根组和子组快照检查读取次数。

默认、显式 auto 和手动 K=2 三个受限正例已就绪，执行时 GPU 0 OOM。空闲卡从 15728902144 降到
13382189056 字节，减去非分页权重 4530176 字节、4 个 384 MiB 专家槽和 384 MiB KV 后，
其他显存开销为 328916992 字节，超过初测预留的 256 MiB。复测按空闲卡测量值校准。
独立负例在建好双槽后申请 402653184 字节 KV 时失败，符合预期。原报告保留。

**2026-12-13，用户回传复测 ec7db5a3。** 服务器报告目录
`20261213T015056Z_offload_limits_retry_f21c97f8/20261213T015102Z_offload_limits_aad31fa9/`。
预算组 19/19，显存组 7/7，汇总 PASS 26/26，退出码 0。根组快照只记录一次，
上限 18253611008 字节、已用 1073741824 字节，可用 16 GiB。真实容器限额未改动。
显存组空闲卡自动和手动均建 4 槽。按实测校准后，前向余量为 369098752 字节（352 MiB），
三个受限正例在容量检查时均有 1583611904 字节可用，扣除非分页权重和 KV 后只能放两个专家。
负例仍保持原条件，1046740992 字节可用时建好两个槽再按预期报 KV 分配失败。
本次更正测试预留量，未验证原先 256 MiB 余量下可完成前向。

按组采用复测 26 项和初测未重跑的小模型 3 项、大专家 10 项，合计 **39/39**。
19 项为独立预算计算，20 项为模型流程，含 6 项预期拒绝。14 条生成记录均为 exact，
包含 3 条全显存基线自检和 11 条分页对照。大模型使用四卡 EP 全显存对照，小模型和显存组使用单卡对照。
五轮按各自实际版本累计 91 + 20 + 19 + 45 + 39 = 214 项，复测不重复计入。

<a id="load-v100-paging"></a>

**2026-12-13，第四轮准备。** 用户回传服务器 `deffb46b`，四张 V100 各空闲 16145 MiB，
容器内存上限 91630862336 字节，结果盘余量 45 GB。[第四轮方案](../docs/cpu_offload/V100_TEST_PLAN.md#第四轮单卡专家分页)
使用单卡合成 Qwen2 MoE。离线检查用例展开、夹具、配置和合成事件，未在本地编译。

**2026-12-13，用户回传第四轮 fc7d9d1a。** 服务器报告目录
`20261213T011150Z_offload_round4_d961dd9b/20261213T011210Z_offload_paging_fb277f63/`。
汇总 PASS 45/45，退出码 0。22 个生成用例和 23 个预期拒绝用例。52 条生成记录均为 exact，
其中全显存基线自检 12 条，分页与同形状基线对照 40 条。四轮按各自运行版本累计
91 + 20 + 19 + 45 = 175 项，复测不重复计入。各项范围以主表为准。

GPU 0 容量检查时，非分页权重 4530176 字节，单个专家 402653184 字节，KV 预留 134217728 字节。
空闲时可用 15728902144 字节，auto 建 4 槽。受限时可用 1281622016 字节，
扣除非分页权重后足够 3 槽，再扣除 KV 仅够 2 槽。默认和显式 auto、手动 K=2 及 LRU 用例均为 2 槽。
可用 476315648 字节时，放下最小单槽后不足以预留 KV，按预期在读取权重前拒绝。
本轮同步读回只验证功能，未测性能。

<a id="load-v100-real"></a>

**2026-12-12，第三轮模型准备。** 用户回传服务器 `f39dccac`，`/home/models/Qwen3-4B/`
占用 7.6G，三个权重分片和 tokenizer 通过校验，四张 V100 当时均空闲。
[第三轮方案](../docs/cpu_offload/V100_TEST_PLAN.md#第三轮真实稠密模型) 使用 36 层真实稠密权重。
本地离线核对参数、分片形状、合成事件及拒绝分支，28/28 通过，未在本地编译。

**用户回传初测 ea113999。** 结果在
`20261212T154130Z_offload_round3_f396f331/20261212T154132Z_offload_real_a6337722/`。
18/19，退出码 1，36 条请求均为 exact。单卡显式 copy 四线程的 399 次读取来自 3 个分片，
同文件重叠 77 对，跨文件重叠 0 对。串行清单、权重摘要、搬运和生成已通过。
并发派发改为按源文件轮转后，保留同一判据，在服务器增量编译后复测 19 项。

**2026-12-12，用户回传复测 82d32501。** 服务器报告目录
`20261212T155405Z_offload_real_retry_e659badf/20261212T155428Z_offload_real_721ec19e/`。
汇总 PASS 19/19，退出码 0。18 个推理用例含 2 个全显存基线，每项用中英文请求各 1 条，
共 36 条均为 exact。另 1 项为负步长拒绝。单卡显式 copy 记录 4 个线程、399 次读取，
其中分片 3 的读取区间为 [3652386202646322, 3652386213338300) ns，
另一线程读取分片 2 的区间为 [3652386206867844, 3652386217663471) ns，
交集 6470456 ns。以上按用户回传的进程读取时间统计，不代表物理磁盘带宽或加速比。

<a id="load-v100-capacity"></a>

**2026-12-12，第二轮显存边界。** [第二轮方案](../docs/cpu_offload/V100_TEST_PLAN.md#第二轮显存边界)
独立于首轮 91 项。每种拓扑先跑两种形状的全显存及卸载对照，再按同配置实测余量施压。
本地仅检查 Python 夹具、参数和合成日志，34/34 通过，未在本地编译或运行 GPU。
用户回传 `a0c18f61` 初测 15/20，退出码 1，证据目录
`20261212T151333Z_offload_round2_b424e9a6/20261212T151338Z_offload_capacity_f8cfb10f/`。
单卡与 TP4 模块组共 10/10，受限时 rank 0 可用 537133056 字节，copy 触发预期 OOM，
UVA 生成 exact。单卡双槽受限时可用 535035904 字节，按预期拒绝。单槽已建池，
前向报 FT paged cache CUDA OOM。TP4 两个空闲对照生成 exact，但共享 stderr 在第 128 字节
拆开指针，两项受限测试缺少标定。原报告保留。调整建池目标并集中写入日志后，仅复测两组预取。

**2026-12-12，用户回传预取复测。** 服务器版本 `a0ef707a`，预取 10/10，退出码 0。
建池前目标余量由 512 MiB 调至 608 MiB，为建池后的常驻权重、分页缓存及工作区留出空间。
TP4 的空闲双槽及单槽对照可用 16118972416 字节，受限两项均为 635699200 字节。
双槽在建池阶段按预期拒绝，单槽跨层及跨轮使用相同地址并通过生成对照。
按拓扑和配置汇总，模块沿用 `a0c18f61` 的 10 项，预取采用此次复测的 10 项。
合计 20/20，未重测最初的 512 MiB 单槽压力点。后续扩展见第六、八、九轮。UVA 映射失败见 LOAD-21。

<a id="load-v100-first"></a>

**2026-12-12，V100 首轮服务器回传。** 用户在 C.65454449 上运行，根目录为
`test/distributed/results/20261212T131704Z_offload_first_e596ebe9/`，
单卡报告子目录为 `20261212T132253Z_offload_placement_7e9ca34e/`。
回传含 worker 构建完成、独立目录 NCCL 动态库路径、单卡放置汇总 PASS 及总退出码 0。
参数脚本先于构建执行，按遇错即停的命令和总退出码推定其通过。服务器 Git 提交及逐项 JSON 未随本次日志回传。

<a id="load-v100-tp4"></a>

**2026-12-12，V100 四卡服务器回传。** 用户在 C.65454449 上运行，提交 `bd185feabe66273c664fc40152a8aa5a9928d58a`，
根目录为 `test/distributed/results/20261212T133030Z_offload_tp4_3c7cf2cc/`。四卡 P2P 读写矩阵均显示 OK。
`20261212T133031Z_offload_placement_6c3583c6/` 初始化 9/9 通过。原推理报告
`20261212T133125Z_weight_offload_43bc22bf/` 为 23/25，总退出码 1。
两项在逐请求生成和各 rank 权重集合检查通过后，因 rank 0 的预取事件顺序判为失败。

用户回传的原日志中，`tp4_group1/native.stderr.log:497` 的第 7 层复制属于 rank 2，
第 1201、1273 行的结束事件属于 rank 1。`tp4_group2/native.stderr.log:536`、第 610 行的结束事件属于 rank 2。
旧检查器把同一行中其他 rank 的事件计入 rank 0。分开后四个 rank 的第 3、7 层均各有 6 次开始和结束。

用户另存的复核报告位于 `test/distributed/results/20261212T134217Z_offload_recheck_965c2ce7/`。
按 `rank-record-v2` 拆分同一行的独立记录，逐 rank 复核六轮预取顺序、槽号及地址，并核对原报告逐请求生成结果。
用户回传两项 PASS、退出码 0。复核只读取历史证据，原始失败报告保留。

本地以这些混排行和合成事件验证解析，记录在 `test/distributed/results/20261212T134126Z_offload_prefetch_static_263378d9/`，未运行 GPU 推理。

<a id="load-v100-dp"></a>

**2026-12-12，V100 普通 DP 首次准备。** 用户回传 `test/distributed/results/20261212T134902Z_offload_dp4_240d4075/`。
服务器已快进到 `master` 的 `c090b20cdc9512cdc271113444cddc8a06fe9e15`。
增量编译之前导入 `tokenizers` 报 `ModuleNotFoundError`，外层命令退出码 1，未产生 DP 用例结论。

**2026-12-12，V100 普通 DP 重试。** 用户回传 `test/distributed/results/20261212T135551Z_offload_dp_retry_896c3e5f/`。
服务端提交仍为 `c090b20cdc9512cdc271113444cddc8a06fe9e15`，分词依赖和增量构建均完成。
普通 DP 与混合 DP/TP 汇总 PASS，退出码 0。8 个用例使用自动生成的 8 层 Qwen3，独立于真实模型下载。

<a id="load-v100-model"></a>

**2026-12-12，Qwen3-0.6B 下载。** 同次运行的独立下载任务使用官方版本 `c1899de289a04d12100db370d81485cdf75e47ca`。
用户回传 7 个文件下载完成，但重定向后权重和分词器的文件名变为哈希值，按标准文件名校验时报文件不存在，下载任务退出码 1。
模型准备与 DP、真实模型推理分别统计。

**2026-12-12，用户回传就地复核。** 在 `/workspace/models/Qwen3-0.6B/` 复用原始下载内容。
权重和分词器的 SHA-256 均通过，其余 5 个文件的 Git blob ID 均匹配。
通过硬链接补齐标准文件名，原文件保留，模型目录内已记录版本。服务器主分支仍为 `c090b20c`，
构建配置为 CUDA、SM70、进程 TP 开启、PY_API 关闭。

<a id="load-v100-batch"></a>

**2026-12-12，V100 线程 Eager 批内复用首轮。** 用户回传 `c090b20c` 的
`test/distributed/results/20261212T140222Z_offload_batch12_4314858a/20261212T140747Z_offload_batch_89c31330/`。
线程 CUDA 库构建与加载检查通过。GPU 0 使用 Qwen3-0.6B、FP16、关闭前缀缓存和 CUDA Graph。
4 种形状各测全显存、copy、分组预取，12 项均报 `step=0: token is not a greedy maximum`，退出码 1。

用户复核原始输出，4 个全显存基线合计 34 步都返回 0，首个合批请求第 1 步最高分是 315。
copy 和分组预取共 68 步均选中本步最高分，但缺少有效的全显存生成对照。
旧版 C++ 全词表采样对零温度求倒数，正分数会同时变为正无穷。修复位置见
[fastllm.cpp:3612](../src/fastllm.cpp#L3612)。旧报告及原始 token 保留，须重新自由生成。

用户另以原搬运检查器复核 8 份日志。第 3 层 Gate/Up 权重每份 12,582,912 字节。
两种模式的 8 请求 Decode 合批各消费 1 份，逐请求各消费 8 份。1024-token Prefill 整块各消费 1 份，
分成 4 个 256-token 块各消费 4 份。对应 12、96、12、48 MiB。

本地 Python 合成检查目录为 `test/distributed/results/20261212T141606Z_offload_batch_static_cbc62363/`。
覆盖正常报告、基线无效、请求缺失、搬运与生成同时异常、候选等级接受和退出码。未本地编译或运行 GPU。

<a id="load-v100-batch-retry"></a>

**2026-12-12，V100 线程 Eager 批内复用复测。** 用户回传
`test/distributed/results/20261212T142157Z_offload_batch_retry_2e148dab/`。
更新主分支并增量构建后，CUDA 库检查通过，线程 Eager 批内权重复用汇总 PASS，退出码 0。
复测沿用 8 请求合批及逐条 Decode、1024-token Prefill 整块及四分块，分别运行全显存基线、copy 和分组预取。
汇总通过覆盖 4 个基线、8 个卸载对照及目标权重搬运校验。未回传逐请求接受等级，不推断全部 exact。
远端 `master` 的 `7ff51ab3` 与 `sk` 的 `5f552b30` 文件树相同。服务器此次具体提交以运行目录中的记录为准。

<a id="load-v100-pd"></a>

**2026-12-12，V100 PD 卸载启动首轮。** 用户回传 `7ff51ab321517e58d76bcab3d8122f41a63ece18` 的
`test/distributed/results/20261212T143028Z_offload_pd5_4dcd1acb/20261212T143030Z_offload_pd_b4aa37cd/`。
原生构建和扩展路径核对通过。全部 5 项在 P 端失败，退出码 1。每项 P 均有两条权重检查记录，D 均未启动。

- `p_paging`、`d_paging_tp2` 的 P 以退出码 1 结束，报 `invalid FT paged prefix cache resources/backend`。
  普通 TP 的专家分页会预建 KV 页池，旧会话把首次就绪当成卸载，要求预留容量也为零。新检查仍要求首次就绪时无页面占用和历史计数，卸载后容量归零。
- `d_group`、`independent_modes`、`d_missing_switch` 的 P 均已生成原生就绪记录。健康探测未带认证，旧脚本把 HTTP 错误一律重试，180 秒超时后服务退出码为 143。
  [正式接口 service.py:204](../tools/fastllm_pytools/pd/service.py#L204) 对未认证请求返回 401。已改为[带认证的健康探测 run_weight_offload_pd.py:49](../test/distributed/run_weight_offload_pd.py#L49)。

本地 `test/distributed/results/20261212T144506Z_offload_pd_static_43a60898/` 共 38 项 Python 检查通过。
使用正式 HTTP 处理器和模拟健康状态复现 401，分别核对 P、D 带认证请求。页池证据使用合成数据。
未本地编译或执行 GPU 推理。首轮失败报告保留，服务器复测记录见下方。

<a id="load-v100-pd-retry"></a>

**2026-12-12，V100 PD 卸载启动复测。** 用户回传服务器更新至 `origin/master` 的 `b5b317ad`，
P/D 独立权重放置汇总 PASS，原 5 项逐项 PASS，退出码 0。远端该合并提交与 `sk` 的 `005c41e4` 文件树相同。
本次回传未附复测目录名。按[原用例矩阵 run_weight_offload_pd.py:159](../test/distributed/run_weight_offload_pd.py#L159)核对范围如下。

- `p_paging`、`d_group`、`independent_modes` 核对两端就绪及模型标识一致。
  [逐 rank 校验 run_weight_offload_pd.py:35](../test/distributed/run_weight_offload_pd.py#L35)覆盖第 0 层专家 0 的 Down 权重和第 3 层 Attention 输出投影的放置、字节数与内容摘要。
- `d_missing_switch` 和 `d_paging_tp2` 分别验证 D 缺少总开关和 TP=2 开启专家分页时按预期拒绝。
  [拒绝检查 run_weight_offload_pd.py:119](../test/distributed/run_weight_offload_pd.py#L119)要求 D 非零退出、错误原因匹配，且无就绪、读权重或原生 worker 日志。

本组覆盖启动隔离。完整 P→D 请求生成、显存压力和性能测量均在本轮 91 项范围之外。

### 通用 KV 与实例路由

| 编号 | 事项 | 实现状态 | 验证状态 | 验收状态 | 下一步 |
| --- | --- | --- | --- | --- | --- |
| [KV-01](#kv-01) | PD / 非 PD 共用淘汰、抢占与重算 | 部分实现（PD已接入；公共分页LRU已修复） | 公共页池CPU回归KV-01A及P侧压力LRU模型S11-06已通过；其余跨路径待验 | 部分验收 | 公共页管理器由C++实现LRU和引用保护，Python仅编排/报告；S11-06修复后PASS/exact，原FAIL保留；07输出FAIL，不扩大为完整抢占恢复或非PD模型验收 |
| [KV-01A](#kv-01a) | 公共分页管理器CPU回归（原5项＋3项LRU） | 已实现（正式C++页管理器；Python编排/报告） | 已通过（2026-11-30用户回传132543Z页池退出码0、8/8 PASS；非代理运行） | 验收成功 | 覆盖完整页/内容、位置隔离、多池前缀、活动清理、淘汰及LRU冷尾页/复用观测/受保护后代；不替代GPU、S11-06～08或完整跨路径验收 |
| [KV-02](#kv-02) | 普通 TP / Attention DP/EP KV 布局统一 | 未实现 | 待验证 | 未验收 | 讨论布局、管理接口与迁移范围 |
| [KV-03](#kv-03) | [KV 分层缓存命令行总开关](../docs/kv_hierarchical_cache.md#cli) | 待实现 | 待验证 | 未验收 | 对齐 SGLang 的 `--enable-hierarchical-cache`，核对默认关闭和显式开启行为 |
| [KV-04](#kv-04) | [KV 分层缓存自动分配的主机内存占比上限](../docs/kv_hierarchical_cache.md#capacity) | 待实现 | 待验证 | 未验收 | 接入 `--hicache-host-memory-fraction`，核对默认值、取值范围和同机各 Rank 的合计预算 |
| [KV-05](#kv-05) | [KV 分层缓存写入策略选择](../docs/kv_hierarchical_cache.md#write-policy) | 方案待确认 | 待验证 | 未验收 | 建议引入 `--hicache-write-policy`，对齐三种策略名称和默认值 |
| [KV-06](#kv-06) | PD 分离场景下的 KV 分层缓存 | 待讨论 | 待定 | 未验收 | 后续单独讨论 P、D 两端的缓存配置及其与 KV 交接的关系 |
| [KV-07](#kv-07) | [KV 分层缓存传输后端选择](../docs/kv_hierarchical_cache.md#io-backend) | 待实现 | 待验证 | 未验收 | 接入 `--hicache-io-backend`，默认 `auto`，支持指定 `direct` 或 `kernel` |
| [KV-08](#kv-08) | [主机内存缓存模式](../docs/kv_hierarchical_cache.md#host-memory-mode) | 待实现 | 待验证 | 未验收 | 第一阶段 `--hicache-host-memory-mode` 默认且仅支持 `cache`，拒绝 `buffer_only` |
| [KV-09](#kv-09) | [主机内存中转模式](../docs/kv_hierarchical_cache.md#host-memory-mode) | 后续阶段（依赖 L3） | 待验证 | 未验收 | 接入 L3 后支持 `buffer_only`，核对传输完成后缓冲区复用及 L3 回载 |
| [RT-01](#rt-01) | 实例内路由统一与默认 load | 部分实现（PD/配置已接入） | 待验证 | 未验收 | 核对完整服务共用与默认/显式策略 |
| [RT-02](#rt-02) | 健康副本轮询与忙碌目标排队 | 待核对 | 待核对 | 未验收 | 核对两类后端与完整服务的覆盖 |

### 推理服务可观测性与性能监控

| 编号 | 事项 | 实现状态 | 验证状态 | 验收状态 | 下一步 |
| --- | --- | --- | --- | --- | --- |
| [OBS-01](#obs-01) | 推理性能（TTFT、ITL、输出吞吐量） | 待核对 | 待验证 | 未验收 | 用请求时间戳和输出 Token 数复算 |
| [OBS-02](#obs-02) | 资源利用（GPU 利用率、显存占用、内存带宽） | 待核对 | 待验证 | 未验收 | 按设备和采样时间核对硬件读数 |
| [OBS-03](#obs-03) | 缓存监控（KV Cache 使用率、前缀缓存命中率） | 待核对 | 待验证 | 未验收 | 对照页池占用和前缀复用记录 |
| [OBS-04](#obs-04) | 调度监控（排队时间、请求并发数、抢占次数） | 待核对 | 待验证 | 未验收 | 对照请求入队、运行和抢占事件 |

### 验证规则

| 编号 | 事项 | 实现状态 | 验证状态 | 验收状态 | 下一步 |
| --- | --- | --- | --- | --- | --- |
| [QA-01](#qa-01) | 全项目准确性判定与 WARNING 迁移 | 部分实现（2026-11-28 三级接受；生成不再 numeric） | 共享比较器、HF 及 PD Token-only 适配的 CPU 范围已通过，见 QA-02；其余入口与 GPU 待验 | 部分验收 | 补齐 PD 同请求候选证据，继续核对其他入口；历史报告保留 |
| [QA-02](#qa-02) | 三级生成判定、汇总及退出码的 CPU 回归 | 已实现（Python） | 已通过（5 份后台脚本共 45 个测试方法，退出码均 0） | 验收成功 | 范围仅限纯 Python 判定/编排；不替代 GPU、全项目迁移或 PD 候选采集 |

### 已完成事项

| 编号 | 事项 | 实现状态 | 验证状态 | 验收状态 | 下一步 |
| --- | --- | --- | --- | --- | --- |
| [DOC-01](#doc-01) | PD 设计、功能清单与框架图整理 | 已实现 | 已通过（文档检查） | 验收成功 | 保留说明；功能验收单独跟踪 |
| [DOC-02](#doc-02) | TP 框架图与配套 README | 已实现（SVG、Markdown） | 已通过（2026-11-30 图文与源码核对、链接及 SVG 结构静态检查） | 验收成功 | 保留可编辑图与实现定位；范围仅限文档交付 |

## 需求与验证详情

以下折叠区保留原始需求和历史记录，包括当时的“实现、验证、下一步”。
**当前状态以表格和每项开头为准**；历史“尚未实现”不覆盖后续代码接入，历史“已实现”不覆盖后续回退。
前缀问题的诊断、修复和复验步骤集中在 EP-01；验收阶段一也引用同一事项，避免重复计数。

<details>
<summary>历史状态口径（2026-11-21 / 2026-11-26）</summary>

状态核对日期：2026-11-21。每条待办分别记录**实现、验证、下一步**；“已有实现”或
“已有脚本”不等于验收通过。“待核对”表示尚未取得足够结果，不代表确定未运行。
服务器结论依据用户回传，未通过 SSH 读取。完成并通过所需验证的待办保留条目及其专属说明，
标记“验收成功”；下面已通过的局部结果作为未完成事项的验收证据保留，不代表整个事项验收通过。

2026-11-26 准确性比对规则已更新为全项目适用：优先 exact、Top-5、Top-5 加容差，数值比对
放最后；前三种比对不通过仍判 FAIL，仅数值性比对不通过记 WARNING。
下文历史 FAIL 仍按原报告保留，不代表新规则已接入脚本；
迁移状态见[全项目准确性比对规则](#全项目准确性比对规则)。

</details>

<a id="ep-01"></a>

<details>
<summary>EP-01｜前缀缓存命中/未命中输出一致性｜未通过</summary>

**当前状态（2026-11-27）**：实现：部分实现（前缀未修复）；验证：未通过；验收：未通过。
**下一步**：先讨论最小诊断，定位首差。

七个诊断与复验子步骤保留如下；本次仅整理文档，不恢复已回退的诊断代码。

原始需求与历史记录：

- [ ] **Attention DP/EP：批次不变模式下，前缀缓存命中与未命中的输出不一致**

记录日期：2026-11-21。
实现：专家 Gate/Up、Down 批次不变 GEMM 已实现；前缀命中差异尚未修复，临时诊断已回退。
验证：专家算子和部分无缓存生成已通过；缓存相关完整生成仍 FAIL，证据见下文。
下一步：先讨论最小验证方案，再定位首差；本次状态整理不恢复诊断代码或启动 GPU 测试。

## 问题范围

模型为 Qwen1.5-MoE-A2.7B-Chat，FP16，四张 V100-SXM2-32GB，Attention DP=4 / EP=4。
开启批次不变模式，每请求输入 1024 Token、输出 128 Token，贪心生成、禁用 EOS 提前结束。
当前专家 GEMM 算子验证及部分无缓存完整生成用例已通过，但完整生成验收仍有失败。

最小关注用例：

- `prompt1024_output128_graph0_hot_c1_simultaneous`
- `prompt1024_output128_graph0_cold_c8_simultaneous`

完整矩阵日志中，Graph 开启时也出现对应缓存场景失败。现有详细诊断针对上述两个 Eager 用例。

## 已有证据

- 热缓存、单请求：5 个请求均复用 1023 Token，全部与无缓存单请求基准不同。
- 每轮冷启动、并发 8：20 个未命中请求全部与基准一致；20 个复用 1023 Token 的请求全部不同。
- 上述 25 个命中请求都从第 99 个生成 Token 开始分歧：实际 Token 为 3，基准为 20；
  每个完整输出序列有 29 个位置不同。
- 同一轮、同一 rank 的命中/未命中请求，在相同输入 Token 历史下比较已保存的 logits：
  5 轮 × 4 个 rank × 第 2、79 步，共 40 组比较全部存在数值差异。
- 第 2 步最大绝对差约为 0.038，平均绝对差约为 0.007，151934 个元素不同；
  第 79 步最大绝对差约为 0.041，平均绝对差约为 0.006，151935 个元素不同。
  完整精度以服务器 logits 对比目录中的 `diagnosis.json` 为准。
- 各轮、各 rank 在同一采样位置的上述差异统计相同。第 2、79 步选出的 Token 仍相同，
  第 99 步才出现输出 Token 分歧。第 2 步是已保存位置中最早观察到差异的位置，
  不能据此断定它就是首次发生数值差异的步骤。

这里的 `cold` 指每轮开始前清空缓存，缓存功能仍启用；四个 rank 各有一个活动请求槽位。
并发 8 时，后续排队的相同 Prompt 请求可以复用前面请求刚保存的前缀，因此一轮包含
4 个未命中请求和 4 个命中请求。请求编号不代表实际准入先后。

## 待讨论与验证

- [ ] 优先验证用户提出的假设：目前只完成专家 Gate/Up、Down GEMM 的不变性处理，
  其他环节在“完整计算 1024 个输入 Token”与“恢复 1023 个 Token 的 KV 后计算最后 1 个 Token”
  两种条件下可能产生差异。该假设尚未证实，不能直接认定具体算子或缓存复制错误。
  实现：专家处理已落地，其他环节未因该假设直接替换。验证：现有日志证明两条路径有差异，
  尚不能证明具体原因。下一步：确定同输入条件下的最小对照方案。
- [ ] 比较恢复的 KV 与对应原始 KV，并定位最后一个输入 Token 在两条路径中
  首次出现差异的层或算子；保持同输入、同权重、同位置及正式执行路径。
  实现：此前临时前缀逐层诊断已回退，当前没有保留该次诊断入口。
  验证：缺少已确认的 KV 对比及逐层首差结果。下一步：讨论后再决定恢复或重做采集支持。
- [ ] 检查诊断采集是否影响结果，先核对重放，再做逐层归因。
  实现：尚未完成该项对照。验证：缺少采集开启/关闭及重放的一致性结论。
  下一步：与诊断方案一起设计对照，确认采集本身不改变待定位现象。
- [ ] 依据实际首差决定最小修复范围。继续遵循“先解决已定位的 MoE 差异，再逐步完成
  全链路验证”的顺序，复用现有 CUDA Graph 流程，不预先替换整条链路。
  实现：前缀问题的修复尚未实施。验证：尚无对应修复版本的通过结果。
  下一步：定位具体差异后确定最小改动，不根据未证实的假设扩大替换范围。
- [ ] 明确测试名称与缓存口径，区分“每轮缓存从空开始”和“每个请求都不命中”。
  实现：本文已说明 cold 的含义，已有诊断输出记录逐请求复用长度；测试命名和报告口径
  尚未全面核对。验证：已观察到 cold 并发 8 同时包含命中和未命中请求。
  下一步：核对后续脚本与报告是否准确表达这两种条件。
- [ ] 后续诊断和验收脚本各自最多 50 个 case，全部后台运行，保存进程标识、日志和退出码。
  实现：规则及本轮分批后台验收入口已落实；旧完整不变性矩阵仍需按上限组织独立批次。
  验证：本轮调度器的 CPU 检查通过，服务器已有部分批次结果；后续诊断尚未验收。
  下一步：每次新增或恢复脚本时核对展开用例数、后台启动及失败证据。
- [ ] 修复后复验原始第 99 个 Token 分歧用例，再分批完成不同长度、并发、准入顺序、
  Eager/Graph 和缓存状态的完整生成验收；HF 对齐与性能结论继续独立判定。
  实现：生成验收脚本已有，前缀修复尚未完成。验证：旧扩展矩阵 FAIL，尚无修复后完整 PASS。
  下一步：修复后先复验最小失败场景，再按每脚本最多 50 项完成矩阵。

## 服务器证据位置

以下是用户服务器上的路径，当前本地工作区不保证存在。结论来自用户粘贴的服务器输出，
没有通过 SSH 读取远端文件。

- 完整生成验收目录：
  `/home/project/vllm_fastllm/test/distributed/results/20261120T101108Z_moe_invariant_background_23a493e9/20261120T101108Z_moe_batch_invariant_d4e2a5f0`
- 缓存命中与首次 Token 分歧诊断：
  `/home/project/vllm_fastllm/test/distributed/results/20261120T164429Z_moe_prefix_diagnosis_81476bc6`
- 同 rank、同历史 logits 对比：
  `/home/project/vllm_fastllm/test/distributed/results/20261120T170204Z_moe_prefix_logits_1a0b0d42`

用户已删除 `prompt1024_output128_graph0_off_c1_baseline.json`。后续读取已有结果时，
可使用失败用例保存的比较记录，以及冷启动并发 8 中未命中且与基准一致的请求作对照，
不要再把该已删除文件设为必需输入。

## 实施状态

2026-11-20 曾临时新增前缀逐层诊断支持及脚本，随后按用户要求全部回退；
这些临时修改未提交、未推送，不能认为服务器已有该诊断入口。
后续先讨论验证方案，再决定是否重新实现。此前已提交的专家批次不变实现和性能汇总保留。

</details>

## 全链路批次不变性补齐

<a id="ep-02"></a>

<details>
<summary>EP-02｜全链路批次不变性｜未通过</summary>

**当前状态（2026-11-27）**：实现：部分实现（专家 GEMM）；验证：未通过；验收：未通过。
**下一步**：定位后逐步补齐，复验完整 Token。

原始需求与历史记录：

- [ ] **在已完成的 MoE 专家 GEMM 基础上，逐步验证并补齐其余环节的批次不变性。**
  实现：当前新增的固定计算配置只接入路由专家的 Gate/Up、Down GEMM；不能据此称
  整个 MoE 或整个模型已完成批次不变性。路由、共享专家、Q/K/V 投影、Attention、
  Attention 输出投影、最终词表投影，以及归一化、RoPE、激活、残差和专家求和、
  KV 写入与前缀恢复等环节仍复用现有实现，尚未完成全链路验证与必要修复。
  验证：专家算子和部分无缓存完整生成已通过；缓存命中/未命中的完整输出仍有分歧。
  未单独替换的模块不等于已证明不满足不变性，也不能假定其已通过所有场景。
  下一步：继续按“先解决已定位的 MoE 差异，再逐步完成全链路验证”的顺序，使用正式
  输入逐层定位首差；满足要求的实现继续复用，确认差异后再补齐对应环节，
  不预先替换全部算子。复用现有 CUDA Graph 捕获与回放流程，保留缓冲与调用结构约束。
  最终验收：同模式、同请求在并发 1/4/8、不同准入顺序、Eager/Graph 及缓存
  关闭/冷/热状态下完整生成 Token 一致；HF 对齐作为独立验收，不混为同一结论。

</details>

## Attention DP/EP 交付进度与剩余验收

<details>
<summary>2026-11-21 服务器进度与验收阶段说明</summary>

2026-11-21 根据用户回传结果整理。当前首版范围为四卡 V100、Qwen1.5-MoE-A2.7B-Chat、
FP16；以下区分已确认结果与尚缺当前版本服务器报告的项目，不把“有测试脚本”视为通过。

已确认的进度：

- 服务器构建已通过，MoE 专家批次不变 GEMM 验证已通过。
- 1024 输入、128 输出、关闭前缀缓存、并发 1/4、Eager/Graph 的最小完整生成验收已通过。
- 扩展生成矩阵已返回 FAIL，已知阻塞是上述前缀缓存复用一致性问题；
  当前未取得完整服务器汇总，不能准确给出全部通过/失败 case 数量。
- 已测同一长度和输出数下、关闭缓存、并发 1/4、Eager/Graph 的旧/新路径性能。
  并发 1 的有效加速比分别为 1.199、1.179；并发 4 标记不可直接比较。
  这些是现有版本的局部结果，后续修复版本仍需按影响范围复测。
- HTTP、小模型及既有 TP/DP 回归、HF 对齐与其余生命周期结果待核对。
  已收到的本轮部分结果见下方；缺少报告不等于确定没有运行，HF 历史失败继续单独保留。

剩余工作按四个验收阶段管理；阶段数量不代表固定测试运行次数，修复后的新失败需要继续定位：

</details>

<a id="ep-01-stage"></a>

<details>
<summary>EP-01｜前缀缓存命中/未命中输出一致性｜未通过</summary>

**当前状态（2026-11-27）**：实现：部分实现（前缀未修复）；验证：未通过；验收：未通过。
**下一步**：先讨论最小诊断，定位首差。

这是 EP-01 的阶段一验收条件，与前缀问题共用状态。

原始需求与历史记录：

1. [ ] **收敛已知缓存一致性问题。** 先讨论最小验证方案，定位并修复具体差异，复验
   1024→128 的缓存命中/未命中场景及并发 1/4/8、Eager/Graph。既有第 79 个 Token
   用例与本次第 99 个 Token 用例均保留；仅在影响专家实现时补跑对应算子验证。
   实现：原专家差异已处理，前缀差异未修复。验证：无缓存最小矩阵通过，缓存矩阵失败。
   下一步：先讨论并定位前缀路径首差。

</details>

<a id="ep-03"></a>

<details>
<summary>EP-03｜完整正确性与回归矩阵｜未通过</summary>

**当前状态（2026-11-27）**：实现：部分实现（已有脚本）；验证：未通过（仅局部 PASS）；验收：未通过。
**下一步**：修复后拆分 165 项矩阵，每脚本 ≤50。

原始需求与历史记录：

2. [ ] **完成正确性与回归矩阵。** 固定修复版本，覆盖 512/1024/1792 输入、128 输出、
   并发 1/4/8、Eager/Graph、缓存 off/cold/hot、三种准入方式，每组合至少 5 轮。
   原计划为 162 个组合加 3 个长度基准，共 165 个独立 case。先拆分测试入口，
   每个脚本含基准在内最多 50 个 case，全部后台运行；分组报告必须能核对完整覆盖。
   核对并补齐受影响的小模型、原有 TP/DP 回归及独立 HF 对齐报告，不用批次一致性
   PASS 覆盖 HF 失败或其他未通过项目。
   实现：既有生成矩阵和本轮回归入口已有；165 项完整不变性矩阵的合规分批仍待落实。
   验证：只有局部通过及已知失败，缺少固定修复版本的完整覆盖报告。
   下一步：先核对本轮报告，修复后按分批清单补齐全部组合。

</details>

<a id="ep-04"></a>

<details>
<summary>EP-04｜服务与生命周期验收｜未验收</summary>

**当前状态（2026-11-27）**：实现：部分实现（已有入口/测试）；验证：部分通过；验收：未验收。
**下一步**：核对 HTTP、取消、超时等缺项。

原始需求与历史记录：

3. [ ] **完成服务与生命周期验收。** 核对正式 HTTP/CLI 入口、SSE、并发队列、断连、
   取消、超时、EOS、上下文边界、空闲 rank、Graph 捕获/回放、部分前缀命中、LRU、
   缓存清理、worker 故障及退出后的资源释放；先核对现有报告，再补缺失或受修复影响的用例。
   实现：已有正式入口和相关测试。验证：本轮候选生命周期两项通过；旧路径部分前缀
   数值检查失败，HTTP 及其余范围待核对。下一步：读取本轮分项结果，针对未通过或缺证项补验。

</details>

<a id="ep-05"></a>

<details>
<summary>EP-05｜性能与最终交付｜未通过</summary>

**当前状态（2026-11-27）**：实现：部分实现（已有报告入口）；验证：未通过（部分组 FAIL）；验收：未通过。
**下一步**：补缺失报告，修复版本重新对比。

原始需求与历史记录：

4. [ ] **补齐性能与交付材料。** 在通过功能验收的版本上测量约定矩阵，至少 5 轮，
   报告 Median、P95、CV、吞吐、TTFT/逐 Token 延迟、显存和实际执行路径；
   仅对满足可比条件的旧/新输出计算加速比。汇总固定 Git 版本、环境、运行命令、
   原始报告、已知限制和最终验收结论，并更新 `docs/performance/`。
   实现：性能比较、结构化报告和持续汇总入口已实现。验证：已有 1024→128、缓存关闭、
   并发 1/4 的历史局部结果；本轮 512 输入的 off/cold/hot 三组 PASS，1024 off/cold 和
   1792 off/cold 四组因旧路径子项失败而 FAIL，候选四组各六项均 PASS；前三组已确认
   输出一致性失败，1792 cold 的旧路径原始原因待补充。1024 hot、1792 hot 及最终报告待回传。
   下一步：核对本轮测量，功能修复后按影响范围复测，汇总最终版本证据。

</details>

Attention DP/EP 的 `load` 路由统一见 [RT-01](#rt-01)，固定 Split-K 见 [EP-09](#ep-09)，
按需分发见 [EP-10](#ep-10)～[EP-13](#ep-13)；状态统一维护在主表，详情保留范围与证据。
这些后续事项不自动扩大上述首版验收范围。

### 本轮优先事项（2026-11-21）

<a id="ep-06"></a>

<details>
<summary>EP-06｜HTTP、小模型、TP/DP、HF 回归｜未验收</summary>

**当前状态（2026-11-27）**：实现：部分实现（已有脚本）；验证：部分通过；验收：未验收。
**下一步**：核对剩余分项报告并复验失败项。

原始需求与历史记录：

- [ ] 按用户要求，先补齐 HTTP、小模型、TP/DP 回归、独立 HF 对齐及剩余生命周期检查。
  已准备分批后台入口 `test/distributed/run_attention_ep_acceptance_v100.sh`；每份独立脚本
  最多 48 项，包含旧路径及适用的真实模型批次不变模式。当前仅取得部分服务器 GPU 结果，
  尚未完成整组验收，不将脚本准备完成记为这些验收事项完成。
  实现：分批后台入口已提交并用于服务器运行。验证：本地调度检查通过，服务器部分 PASS、
  部分 FAIL，明细见下文。下一步：核对剩余报告并完成必要修正和复验。

</details>

<a id="ep-07"></a>

<details>
<summary>EP-07｜性能与交付材料汇总｜未通过</summary>

**当前状态（2026-11-27）**：实现：已实现（汇总入口）；验证：未通过（3 组 PASS / 4 组 FAIL）；验收：未通过。
**下一步**：核对 2 组缺报及完整测量数值。

原始需求与历史记录：

- [ ] 使用同一入口汇总当前版本性能及交付材料。原始结果保存到 `test/distributed/results/`，
  持续性能汇总保存到 `docs/performance/runs/`。前缀缓存问题保留待讨论；当前性能与服务验收
  不能关闭该问题，修复后的最终交付结论仍需对应版本复测与完整矩阵证据。
  实现：性能与交付材料汇总逻辑已提交。验证：本轮已回传三组性能 PASS、四组 FAIL，
  其中三组已确认旧路径 Eager/Graph 输出分歧，1792 cold 仅确认旧路径失败项，原始原因待补充；
  其余两组状态及完整性能数值待核对。
  下一步：收集本轮报告，区分当前版本结果与修复后的最终交付结果。

</details>

本轮服务器回传（2026-11-21，依据用户粘贴输出，未通过 SSH 读取）：

<a id="ep-08"></a>

<details>
<summary>EP-08｜Decode 分页容量边界用例修正｜未验收</summary>

**当前状态（2026-11-27）**：实现：已实现（测试修正）；验证：部分通过（35 项 Python）；验收：未验收。
**下一步**：服务器复跑 Eager/Graph 两批。

原始需求与历史记录：

- [ ] 复验稠密 Decode 分页 KV 容量边界（Eager/Graph）。原 `reject_kv_limit` 仍按
  连续 KV 的 256 MiB 上限预期拒绝，实际分页路径成功，导致断言失败。已将测试改为
  显式配置每页 4 Token、2 页，分别检查容量 7/8 成功、9 拒绝；检查实际页池配置、
  输出数值及失败清理。35 项纯 Python 回归检查已通过，日志位于
  `test/distributed/results/20261121T033814Z_decode_pool_cpu_ad6a9d1c/`。
  当前待服务器 GPU 验收，原始 FAIL 证据保留，不直接改判 PASS。
  实现：测试修正已提交并推送至 `sk`（`0ed9bdda`），不修改运行时容量限制。
  验证：35 项 Python 检查通过；旧 Eager/Graph 两组均确认因同一旧断言失败，新版本 GPU
  结果尚未回传。下一步：当前验收结束且服务器更新后，后台复跑两个 Decode 批次。

</details>

<details>
<summary>2026-11-21 服务器原始回传：运行目录、分项结果与失败证据</summary>

- 运行目录：`test/distributed/results/20261121T023739Z_attention_ep_acceptance_12648c88/`。
- `layer_ep1` 已 PASS；`layer_ep2` 已开始，但尚未取得该批最终结果。
- `decode_graph0`、`decode_graph1`：提取出的失败项均为 `reject_kv_limit`；原生返回
  `exit=0; status=PASS`，与旧连续 KV 超过 256 MiB 应拒绝的预期不符。
  Graph 组证据位于本次目录下 `decode_graph1/reports/20261121T025138Z_decode_67e4ffe3/summary.json`。
- 普通 DP/TP 回归四组 `dense_dp2_tp1_eager`、`dense_dp4_tp1_graph`、
  `dense_dp2_tp2_eager`、`dense_dp2_tp2_graph` 已收到 PASS 输出；这是普通稠密回归结果，
  不能替代 Attention DP/EP 全链路验收。
- 本轮四个 HF 批次均已回传 FAIL，具体阶段与已取得明细见下文；此前关于
  `hf_legacy_part2` 已通过的反馈被后续明确 FAIL 日志更正。HTTP、完整小模型结果待核对；
  九组性能已收到以下七组结果；1024 hot、1792 hot 尚未回传，不能由运行顺序推断其 PASS。
- `performance_p512_off`、`performance_p512_cold`、`performance_p512_hot`：已收到批次 PASS
  输出，具体延迟、吞吐及旧/新路径加速比仍待读取完整报告。
- `performance_p1024_off`：批次 FAIL。模型为 Qwen1.5-MoE-A2.7B-Chat、FP16，
  Attention DP=4 / EP=4，输入 1024 Token、输出 128 Token，关闭前缀缓存；
  覆盖 Eager/Graph × 并发 1/4/8，旧路径与候选各 6 项、每项重复 5 轮。
  旧路径 `legacy` 为 4 PASS / 2 FAIL；批次不变候选 `candidate` 为 6 PASS / 0 FAIL。
  旧路径失败明细：
  - `perf_prompt1024_output128_graph1_cache_off_concurrency4`：第 1 轮、第 1 个请求，
    第 79 个生成 Token 首次分歧，Graph 为 20、Eager 为 3，双方 rank 均为 0；
    该首个不同请求的输出长度均为 128，共 48 个 Token 位置不同。
  - `perf_prompt1024_output128_graph1_cache_off_concurrency8`：第 2 轮、第 1 个请求，
    第 79 个生成 Token 首次分歧，Graph 为 20、Eager 为 3，双方 rank 均为 0；
    该首个不同请求的输出长度均为 128，共 48 个 Token 位置不同。
  两项原因为 `benchmark modes used different output histories`，重现原始旧路径的
  第 79 个 Token 分歧；上述 48 是记录的首个不同请求的差异数，不能当作整组差异总数。
  外层旧/新比较对应两项为 `legacy_status=FAIL`、`candidate_status=PASS`，因此加速比
  不可直接比较；外层 FAIL 是源用例失败的传播，不是另外两个独立推理故障。
  实现：旧/新路径性能比较入口已有，本次仅更新记录，未修改运行时或放宽断言。
  验证：候选本组 Eager/Graph 对照及相关工作量、路径检查通过；该性能组未单独验收
  不同并发之间的输出一致性，不能替代完整批次不变性矩阵，也不能覆盖前缀缓存或 HF 失败。
  下一步：收集后续批次及最终汇总，保留旧路径失败证据；只对满足可比条件的结果计算
  加速比，功能修复后按影响范围复测。
  证据位于本次运行目录下
  `performance_p1024_off/reports/20261121T050010Z_moe_batch_performance_d9a916af/`：
  `legacy/summary.json`、`candidate/summary.json` 和外层 `summary.json`；
  两个失败用例的逐请求证据为 `legacy/` 下与上述完整 case 名同名的 `.json` 文件。
- `performance_p1024_cold`：批次 FAIL。模型、精度、并行配置、输入输出长度及并发矩阵
  同上述 1024 off 组；前缀缓存开启，每轮开始清空，轮内允许复用新建立的缓存。
  旧路径 `legacy` 为 4 PASS / 2 FAIL，批次不变候选 `candidate` 为 6 PASS / 0 FAIL。
  旧路径失败明细：
  - `perf_prompt1024_output128_graph1_cache_cold_concurrency4`：第 2 轮、第 1 个请求，
    第 79 个生成 Token 首次分歧，Graph 为 20、Eager 为 3，双方 rank 均为 0；
    该首个不同请求的输出长度均为 128，共 48 个 Token 位置不同。
  - `perf_prompt1024_output128_graph1_cache_cold_concurrency8`：第 5 轮、第 1 个请求，
    第 79 个生成 Token 首次分歧，Graph 为 20、Eager 为 3，双方 rank 均为 0；
    该首个不同请求的输出长度均为 128，共 48 个 Token 位置不同。
  两项原因为 `benchmark modes used different output histories`，与 off 组呈现相同的
  第 79 个 Token 分歧；48 仅是首个不同请求的差异位置数，不是整组总数。
  外层比较的两项 FAIL 均为 `legacy_status=FAIL`、`candidate_status=PASS`，
  源用例失败使对应加速比不可直接比较，不另计为独立推理故障。
  实现：本次只补充用户回传证据，未修改性能测试、推理实现或验收断言。
  验证：候选通过的是相同 cold 配置下 Eager/Graph 的对照及相关工作量、路径检查；
  本组不比较 cold 与 off 的输出，也未单独验收跨并发输出一致性，不能据此关闭前缀
  命中/未命中第 99 个 Token 分歧。此次摘要没有逐请求复用量，尚不能把两类分歧归为同根因。
  下一步：收集其余性能结果及最终汇总；缓存状态之间的一致性
  继续按独立完整生成验收处理，保留旧路径 FAIL 和不可比标记。
  证据位于本次运行目录下
  `performance_p1024_cold/reports/20261121T052603Z_moe_batch_performance_7ad6a75e/`：
  `legacy/summary.json`、`candidate/summary.json` 和外层 `summary.json`；
  两个失败用例的逐请求证据为 `legacy/` 下与上述完整 case 名同名的 `.json` 文件。
- `performance_p1792_off`：批次 FAIL。模型、精度及并行配置同上述组，输入改为
  1792 Token、输出 128 Token，关闭前缀缓存；覆盖 Eager/Graph × 并发 1/4/8。
  旧路径 `legacy` 为 4 PASS / 2 FAIL，批次不变候选 `candidate` 为 6 PASS / 0 FAIL。
  两个旧路径失败用例为：
  - `perf_prompt1792_output128_graph1_cache_off_concurrency4`
  - `perf_prompt1792_output128_graph1_cache_off_concurrency8`
  两项均在第 1 轮、第 2 个请求、第 3 个生成 Token 首次分歧；Graph 为 20、Eager 为 3，
  双方 rank 均为 1，实际路径分别为 `decode_cuda_graph` 与 `eager`。
  该首个不同请求的输出长度均为 128，有 125 个 Token 位置不同；125 不是整组差异总数，
  也不表示第 3 个位置之后每个 Token 都不同。错误仍为
  `benchmark modes used different output histories`，但首次分歧位置从此前 1024 输入的
  第 79 个 Token 提前到第 3 个；仅凭这些摘要不能确认具体根因或归因于 Graph 本身。
  外层比较对应两项为 `legacy_status=FAIL`、`candidate_status=PASS`，加速比不可直接比较；
  外层 FAIL 是源用例失败的传播，不新增独立故障计数。
  实现：本次仅记录用户回传的验证结果，未修改推理实现、测试或断言。
  验证：候选本组六项 Eager/Graph 对照及相关检查通过，结论仅覆盖该性能组；
  不替代跨并发、跨缓存状态的完整生成验收或 HF 对齐。
  下一步：补齐 1024 hot 的报告状态，收集后续性能结果及最终汇总；保留本次失败证据，
  仅对满足可比条件的结果计算加速比，功能修复后按影响范围复测。
  证据位于本次运行目录下
  `performance_p1792_off/reports/20261121T062022Z_moe_batch_performance_69e9f29c/`：
  `legacy/summary.json`、`candidate/summary.json` 和外层 `summary.json`；
  两个失败用例的逐请求证据为 `legacy/` 下与上述完整 case 名同名的 `.json` 文件。
- `performance_p1792_cold`：批次 FAIL。输入 1792 Token、输出 128 Token，开启前缀缓存且
  每轮开始清空；模型、精度、并行配置及并发矩阵同上述性能组。
  已收到候选汇总：`candidate` 六项全部 PASS；外层比较为 4 PASS / 2 FAIL。
  外层报告明确以下两项为 `legacy_status=FAIL`、`candidate_status=PASS`：
  - `perf_prompt1792_output128_graph1_cache_cold_concurrency4`
  - `perf_prompt1792_output128_graph1_cache_cold_concurrency8`
  两项比较原因均为 `outputs/cache/workload differ or a source case failed; speedup not comparable`，
  对应加速比不可用；该文字是外层可比性判定，不能当作旧路径的原始失败断言。
  实现：本次仅更新验证记录，未修改测试、推理实现或断言。
  验证：候选本组检查全部通过，已确认两个旧路径失败子项；用户本次未贴出 legacy
  原始失败明细，具体原因、首次分歧轮次、请求、Token 位置及差异数量尚未确认。
  不沿用 1792 off 的第 3 个 Token / 125 个差异位置，也不沿用 1024 组的第 79 个 Token。
  本组候选 PASS 不替代跨缓存状态、跨并发的完整生成验收或 HF 对齐。
  下一步：读取该组 `legacy/summary.json` 的原始 `reason`，必要时核对对应逐请求证据，
  再补齐失败归类；继续收集两个 hot 组状态和最终汇总。
  证据位于本次运行目录下
  `performance_p1792_cold/reports/20261121T064903Z_moe_batch_performance_594f3e4b/`，
  候选与外层结果分别为 `candidate/summary.json`、`summary.json`；旧路径原始明细待提取。
- `hf_legacy_part1` 已回传四项结论：`exact`、`top5`、`top5_near_tie` PASS，`numeric` FAIL。
  证据位于本次目录下 `hf_legacy_part1/reports/20261121T025402Z_moe_full_2c45725e/`。
  已收到四个完整推理数值用例的失败明细：Graph=0/1 × Prefix=0/1 均在 `request0`、
  `step=1`（从 0 计数，即第二个输出位置）、输入历史长 26 时有 15 个 logits 超阈值；
  四组此步实际路径均为 `eager`，最大绝对误差为 0.116。用例累计平均绝对误差为 0.009，
  失败这一步的平均绝对误差为 0.010；展示值保留三位小数，原始精度以报告为准。
  生成对齐通过只说明本组独立生成的 Token/文本一致，不代表完整词表数值验收通过。
  当前严格门槛为 `abs(FT - HF) <= 0.05 + 0.01 * abs(HF)`。日志的 `worst_vocab_id=481`
  是绝对误差最大元素：FT=12.689、HF=12.805、差值=0.116、允许误差=0.178，
  该元素本身未超阈值；15 个失败元素需从原始 logits 中另行筛出，不能把此 ID 当作超差样本。
  实现：尚未修改 HF 数值路径或放宽阈值。验证：已确认数值超差，尚未定位到具体算子；
  当前失败发生在首个请求的比较途中，后续检查不能据此算通过。
  下一步：提取实际超阈值的词表 ID、FT/HF 值与对应容差，再定位共同 Eager 路径差异；
  不将其直接归因为 Graph、前缀缓存或此前旧 KV 容量断言，也不将生成 PASS 覆盖 numeric FAIL。
- `hf_candidate_part1`：`exact`、`top5`、`top5_near_tie` PASS，`numeric` FAIL。
  四个 Graph/Prefix 组合均在 `request0 step=0`（首个输出位置）、输入历史长 25、
  实际 `eager` 路径出现 5 个 logits 超阈值，最大绝对误差 0.076，平均绝对误差 0.009。
  最大差值元素 ID=109990，FT=-0.124、HF=-0.047，允许误差约 0.050，该元素确实超阈值。
  证据位于本次目录下
  `hf_candidate_part1/reports/20261121T030535Z_moe_full_0edb7070/`。
- `hf_legacy_part2`：`exact`、`top5`、`top5_near_tie` PASS，`numeric` FAIL。
  四个 Graph/Prefix 组合均在 `request0 step=0`、输入历史长 31、实际 `eager` 路径出现
  65962 个 logits 超阈值，最大绝对误差 0.614，平均绝对误差 0.071。
  最大差值元素 ID=3056，FT=1.097、HF=0.483，允许误差约 0.055。证据位于本次目录下
  `hf_legacy_part2/reports/20261121T031706Z_moe_full_cedbc145/`。
- `hf_candidate_part2`：`exact` FAIL，`top5`、`top5_near_tie` PASS，`numeric` FAIL。
  generation 的 6 个失败项均为本组第 4 个请求（`request003`），首次 Token 分歧在
  第 5 个输出位置；覆盖 Graph=0/1 下 Prefix=0 的 cold/warm，以及 Prefix=1 的 cold。
  每项的 `failed_elements=1` 表示策略判定失败，不是完整输出只差一个 Token；
  最大绝对误差 1.298、平均绝对误差 0.062 属于生成对齐日志，不能与另一请求的 numeric
  误差混为同一比较范围。严格 Top-5 通过只说明首次分歧时双方所选 Token 互在对方 Top-5，
  不证明后续整条输出一致或实际近同分。
  numeric 的四个 Graph/Prefix 组合均在 `request0 step=1`、输入历史长 32、实际 `eager`
  路径出现 46783 个 logits 超阈值；最大绝对误差 0.350，用例累计平均绝对误差 0.030，
  失败这一步平均绝对误差 0.053。最大差值元素 ID=5360，FT=-2.241、HF=-2.592，
  允许误差约 0.076。上述展示值统一保留三位小数，完整精度以原始报告为准。证据位于本次目录下
  `hf_candidate_part2/reports/20261121T033002Z_moe_full_29c031f6/`。
  验证：已收到三组失败明细；候选第二组生成失败已确认是实际 Token 分歧，其余两组生成
  对齐通过。各组 numeric 首次失败位置不同，不能仅凭首次超差数量或最大误差比较旧/新精度。
  线索：候选第二组的失败清单未包含 Prefix=1 的两个 warm 请求；须读取相应 PASS 行、
  完整 Token 和实际前缀复用量，才能判断是否还存在同请求冷/热输出不同。
  实现：尚未针对这些 HF 失败修改代码或放宽阈值。下一步：优先读取候选第二组
  `request003` 第 5 个 Token 的双方选择、logits 与 Top-5 证据，并比较其冷/热输出；
  numeric 单独按相同输入历史定位逐层首差。批次不变性与 HF 一致性仍分别验收，
  目前不能断定 HF 差异就是“其他模块未补齐批次不变性”造成。
- `lifecycle_legacy`：`joint_lifecycle` FAIL，原因为
  `AssertionError: partial prefix changed actual logits`；`worker_failure_reaps_group` PASS。
  证据位于本次目录下 `lifecycle_legacy/reports/20261121T024434Z_moe_full_f7242e65/summary.json`。
  用户补充的误差统计为：最大绝对误差 0.025，平均绝对误差 0.004，超阈值元素 1600 个；
  此处展示值保留三位小数，完整精度以服务器原始 JSON 为准。
- `lifecycle_candidate`：`joint_lifecycle` 与 `worker_failure_reaps_group` 均 PASS；
  本用例已比较的 logits 最大/平均绝对误差均为 0.000，超阈值元素为 0。
  候选模式执行到了后续 LRU 淘汰和末尾清缓存步骤；这一组已取得通过结果。
- 该失败发生在旧路径、Graph/Prefix 开启时：先缓存输入 `[4, 5, 6]`，再为 `[4, 5, 7, 8]`
  复用两个前缀 Token；清缓存后重算相同请求，并固定后续输入 Token 历史，比较三步完整 logits。
  本检查实际阈值是 `abs(actual - expected) <= 0.008 + 0.008 * abs(expected)`；
  与真实模型 HF 数值对齐使用的阈值不同，不能混淆，也不能为通过而直接放宽。
- 旧路径断言后面的 LRU 淘汰和末尾清缓存检查没有执行到，尚未取得这些步骤的验收结果。
  本次候选模式通过的是“输入 4 Token、复用 2 Token、生成 3 Token”的短前缀场景，
  不能替代此前“输入 1024 Token、复用 1023 Token、生成 128 Token”的失败用例复验。
  旧路径差异尚未定位到具体算子或缓存恢复环节，也不能认定与第 99 个 Token 分歧同根因。

</details>

## 全项目准确性比对规则

<a id="qa-01"></a>

<details>
<summary>QA-01｜全项目准确性判定与 WARNING 迁移</summary>

**规则更新（用户确认，2026-11-28）**：生成按 `exact` → `top5` → `top5_near_tie`
逐级比较，任一通过即接受该请求；未通过单项为 WARNING，后续未执行为 SKIP。
三项均未通过才准确性整体 FAIL，不执行 numeric。执行异常、缺少证据和未完成仍 FAIL。
不同请求可在不同等级接受，整批必须全部完成且通过；历史报告不覆盖。
仅有张量输出的算子采用其专属检查，不强套 Token Top-K，不自动追加到生成验收。

**本次实现范围**：Python 共享生成比较器、HF 生成入口、逐请求报告与根汇总、
批次验收行数、PD Token ID 入口。C++/CUDA 推理、采样、KV 和通信没有改动。
真实生成只运行一次矩阵，不再启动 numeric 参考进程；旧 topk/exact 参数为三级规则
兼容别名。PD HTTP 仅有 Token ID，exact 不同时先记录 WARNING；缺候选证据作为
未能完成比较处理，不伪造 Top5 PASS。该剩余范围见 PD-06。

**已验证范围**：见 QA-02；服务器真实模型与其他独立入口的迁移仍单列，当前状态以主表为准。
2026-11-26 的“前三项任一失败仍整体 FAIL、numeric 最后仅警告”规则已被本次用户指令替代；
旧规则运行报告仅作历史证据保留。

</details>

<a id="qa-02"></a>

<details>
<summary>QA-02｜三级生成判定、汇总及退出码的 CPU 回归</summary>

**约定范围与证据（2026-11-28）**：只验证 Python 比较与编排，模型/native/HTTP 执行使用替身，
不编译、不访问 GPU。5 份独立后台脚本共 45 个测试方法全部通过、退出码均 0，
每份展开的独立用例不超过 50。覆盖逐级短路、三级均失败、WARNING、无 numeric、
缺证据、未完成、中断、执行错误、混合接受等级和批次报告数量；完成代码 Review，
修正上层验收器仍按旧 47 行而非新 39 行计数的问题后补充回归通过。
结果均有命令、PID、stdout/stderr、退出码和 Markdown/CSV/JSON/XLSX：

- `test/distributed/results/20261128T131408Z_test_generation_alignment_b189f674`：14 个方法。
- `test/distributed/results/20261128T131408Z_test_qwen_moe_generation_alignment_bf024cd0`：8 个方法。
- `test/distributed/results/20261128T131408Z_test_qwen_moe_alignment_all_0ca66e40`：8 个方法。
- `test/distributed/results/20261128T131408Z_test_pd_generation_acceptance_04c962d3`：4 个方法。
- `test/distributed/results/20261128T132013Z_test_attention_ep_acceptance_f10a61a8`：11 个方法。

该范围不等于全项目入口迁移完成，不替代服务器编译、GPU 或 PD 候选证据验收。

</details>

## PD 分离实现清单

迁移后的验证范围见 [PD 测试命令与 protocol 说明](../docs/pd_disaggregation/TESTING.md)。

### 本次 C++/CUDA 版本四项验证（2026-11-27 确认）

依据：用户明确确认截图列出的四项均已验证通过；以下结论属于本次 C++/CUDA 版本，
与 2026-11-26 迁移前的 Python 版本 PASS 分开记录。确认日期不代替实际运行时间。
本次原始报告目录、Git 提交、产物加载路径和设备环境尚未回传，后续补充归档；
不从旧版报告推定本次环境或退出码。此次只更新待办，本地未编译、未复跑。
四个阶段各自验收成功；PD 完整功能、模型输出、部署矩阵和性能结论仍按对应事项管理。

<a id="pd-v01"></a>

<details>
<summary>PD-V01｜C++/CUDA 编译与加载｜验收成功</summary>

**当前状态（2026-11-27）**：实现：已实现；验证：已通过（用户确认）；验收：验收成功。
**下一步**：关联模型与生命周期验收见 PD-01。

- [x] **C++/CUDA 编译与加载：验收成功。**
  编译与加载：原生扩展和模型执行器编译成功，运行时成功加载本次构建产物。
  依据：用户本次确认；范围限于本项构建/加载检查或现有测试矩阵。

</details>

<a id="pd-v02"></a>

<details>
<summary>PD-V02｜协议与逻辑映射（protocol）｜验收成功</summary>

**配对修复后的回归证据（用户回传，2026-11-27）**：
`test/distributed/results/20261127T151030Z_pd_protocol_9144c29a`，41/41 PASS，退出码 0，
用户展示的 `stderr.log` 为空。范围为控制、映射及模拟完成事件，不代表真实 CUDA IPC
或模型生成通过；本地未代跑。服务器实际 Git 提交及扩展摘要待从本轮报告 metadata 补充。

原验收记录：

- [x] **协议与逻辑映射（protocol）：验收成功。**
  protocol：41 个现有用例全部通过。覆盖 TP 逻辑映射、八种策略基本选取、MoE 配置、身份/范围校验、完成判断、取消、容量预算及历史 KV 保留。传输完成事件仍为模拟，真实 GPU 内容由 PD-V04 验证。
  依据：用户本次确认；范围限于本项构建/加载检查或现有测试矩阵。

</details>

<a id="pd-v03"></a>

<details>
<summary>PD-V03｜Router 重试边界（router）｜验收成功</summary>

**配对修复后的回归证据（用户回传，2026-11-27）**：
`test/distributed/results/20261127T151030Z_pd_router_64534fa5`，20/20 PASS，退出码 0，
用户展示的 `stderr.log` 为空。完整服务/PD 两种路径均通过；400/401/404 仅尝试一次，
429/500/503、连接中断及未响应的部分输出尝试两次，取消或已响应后不自动重试。
报告中的预期 HTTP/连接异常是拒绝路径证据，case 结果均为 PASS。
范围为正式 Router 与 HTTP 故障注入，不包含 KV 执行或真实 GPU 故障；本地未代跑。
服务器实际 Git 提交及扩展摘要待从本轮报告 metadata 补充。

原验收记录：

- [x] **Router 重试边界（router）：验收成功。**
  router：20 个现有用例全部通过。覆盖完整服务/PD 两种模式下的 HTTP 错误、连接中断、部分输出、取消和已响应边界；允许重试和禁止重试的行为符合用例断言。
  依据：用户本次确认；范围限于本项构建/加载检查或现有测试矩阵。

</details>

<a id="pd-v04"></a>

<details>
<summary>PD-V04｜真实 GPU 传输（ipc）｜验收成功</summary>

**当前状态（2026-11-27）**：实现：已实现；验证：已通过（24/24）；验收：验收成功。
**下一步**：真实模型与 D→P 集成见 PD-22。

- [x] **真实 GPU 传输（ipc）：验收成功。**
  ipc：24 个现有用例全部通过。覆盖实际 GPU 的 pull / push、KV 分片切分与合并、接收内容精确一致、错误交接拒绝后目标不变、取消后停止后续提交及在途访问结束后释放。逻辑 TP 分片检查不等于相同卡数的真实模型部署验收。
  依据：用户本次确认；范围限于本项构建/加载检查或现有测试矩阵。

</details>

<a id="pd-v05"></a>

<details>
<summary>PD-V05｜非 PD 单请求生成基线（普通 TP1）</summary>

**验收对象**：Qwen1.5-MoE-A2.7B-Chat 普通 TP1 完整服务，经正式 Router 生成一个
非流式请求；检查实际输出 Token 数、Token 范围、模型标识、usage、结束原因及非空文本，
保存请求与输出，作为后续 PD 对照的基线。该对象不包含 PD、流式、并发、随机采样或性能验收。

**用户服务器证据（2026-11-27）**：用户回传 `full_tp1_greedy_output32` 为 PASS，
退出码 0；实际 Prompt 25 Token、输出 32 Token，`finish_reason=length`。
Prompt 为“请用一句话介绍北京。”；报告对应固定 seed、贪心生成和忽略 EOS 停止的配置。
用户同时提供了实际生成文本；本次只检查生成与输出结构，不把文本通顺或固定长度通过
当作 PD exact、模型参考实现一致性或自然 EOS 停止语义通过。

测试通过服务器结果目录中的 `check.py` 调用正式 HTTP Router（8001），后端为
`full0` 完整服务（8300）。既有服务启动身份为 `96e58929e1464a1bb7a3de1366ccc474`；
具体基线目录、Git 提交及生成的完整报告仍保存在用户服务器，本地未代跑，尚未取得这些文件。
末尾 Transformers 的无 PyTorch/TensorFlow/Flax 提示来自 Tokenizer 客户端环境；
本次 FT 原生生成已成功，不将此提示当成功能失败。

</details>

<a id="pd-v06"></a>

<details>
<summary>PD-V06｜PD 生成正确性：pull、TP1→TP1、Graph/Prefix 关闭</summary>

**验收对象**：Qwen1.5-MoE-A2.7B-Chat，P 使用 GPU 3、D 使用 GPU 2，各为普通
DP1×TP1；通过 8000 PD Router 与 8001 基线 Router 比较实际输出 Token，要求现有
15 个 generation 用例全部 PASS、退出码 0。Graph 和 Prefix Cache 均关闭；本轮未开启
D→P 回传，多轮用例只覆盖携带完整历史输入的生成。其他传输模式和部署组合独立验收。
最初 P=GPU 1、D=GPU 2 的部署因不支持 P2P 失败；调整只更换 P 的物理 GPU，失败证据保留如下。

**通过证据（用户回传，2026-11-27）**：运行目录
`test/distributed/results/20261127T075011Z_pd_generation_63771bdb`，监督进程 PID 6565；
用户回传退出码 0、汇总 PASS，15 个 case 均 PASS，实际输出 Token ID 的 exact 比较全部通过。
部署为 P 使用 GPU 3、D 使用 GPU 2，基线仍为 GPU 0 上的完整服务。覆盖：

- Prompt 长度 1、128、511、512、513，各含流式与非流式，10 个 case 均生成 8 个 Token。
- 仅首 Token：25 Token 输入，生成 1 个 Token；固定种子采样：25 Token 输入，生成 8 个 Token。
- 并发 2、4；以及携带完整历史输入的 3 轮对话。

本次未开启 D→P 回传；多轮通过不扩展为回传复用通过。报告中的单次延迟不是性能验收，
未包含故障注入、Graph/Prefix 开启、push、其他并行规模或 Attention DP/EP 组合。
判定依据是用户服务器报告，本地未复跑、未编译。原始报告和逐 case 证据仍在服务器，
具体 Git 提交待补充；不因这些信息尚未复制到本地而扩大本项已约定的验收条件。

**首次失败历史证据（用户回传，2026-11-27）**：运行目录
`test/distributed/results/20261127T064714Z_pd_generation_85f9dca6`，监督进程 PID 5617；
部署目录 `test/distributed/results/20261127T063957Z_pd_generation_deploy_4ef26f4b`。
用户回传退出码 1，15 个用例均为 `HTTPError: HTTP Error 503: Service Unavailable`。
启动测试前 full/P/D 和两个 Router 的健康检查通过；随后 D 的健康接口返回 503、
`healthy=false`、`load=0`，已完成拷贝批次和字节数均为 0。该计数只说明没有记录到
成功完成的传输，不能据此断言从未提交传输或确定 GPU 故障原因。

本次没有得到可用的 PD 输出 exact 对照结果，按功能故障记 FAIL，不能归为数值 WARNING。
用户贴出的 D 服务 stderr 为空，Router stderr 只有 Tokenizer 环境提示，未取到原生
stderr/stdout 内容。当前生成测试未保存 HTTPError 的响应正文，服务健康响应也未给出
详细失败原因；下一步提取内部诊断、首个失败 case 的堆栈和实际原生日志，再定位及修复。
结果来源是用户服务器回传；本地未代跑、未编译，服务器 Git 提交仍待补充。

**补充诊断（用户回传，2026-11-27 06:56:48 UTC）**：D 的 `/internal/evidence`
返回 200，`healthy=true`，启动编号仍为 `89d80f8d1dc84262aa3d6be1eb4c4cae`；
监听进程 PID 5295、原生 worker PID 5473。请求记录已为空，GPU 拷贝计数仍为 0，
`eager_decodes=0`，KV 池 16 页全部空闲。首次失败堆栈指向调用 PD Router 的
`actual = request(...)`，不是基线 Router 请求。P/D 原生日志路径已找到，用户贴出的
日志内容为空。当前健康恢复不能覆盖之前 FAIL，也不能证明已修复；现有代码会在交接
记录过期且释放后删除对应传输任务，可能一并清除影响健康判断的失败记录。下一步仅
复现首个请求并立即保存 HTTP 错误正文及 P/D 内部记录，避免原始异常再次随清理丢失。

**单请求复现定位（用户回传，2026-11-27）**：诊断退出码 1，Router 转发前 P、D
均健康；请求 `07b65c5c507f4a7d81d882e6156d4c01`、交接
`d2ba680c44124f66925abe84e98615ac` 在 D 内部记录中保存错误：
`RuntimeError: GPU pair lacks P2P; CPU fallback disabled`。P 的 `prefill_done=true`、
错误为空；D 未完成任何 GPU 拷贝，未执行 Decode。C++ 传输后端在提交拷贝前查询
接收 GPU 对来源 GPU 的 P2P 访问能力，不支持时触发该拒绝；这不是输出数值差异。
本次部署为 P 使用物理 GPU 1、D 使用物理 GPU 2，之前已通过的 IPC 验证使用 GPU
0、1，不能将那一对设备的通过结论扩展到任意组合。下一步核对服务器拓扑、设备 UUID
及实际映射，选择支持 P2P 的组合重新部署，再验证同一 TP1→TP1 配置。CPU 中转仍属
PD-23 后续范围，本轮不取消能力检查或绕过拒绝。诊断目录保存在用户服务器
`PD_PROBE_DIR` 中，具体目录名尚未回传；本地仅核对源码和记录证据，未编译、未代跑。

**拓扑确认（用户回传，2026-11-27）**：`nvidia-smi topo -p2p r/w` 均显示 GPU
0↔1、2↔3 为 `OK`，其他跨组组合为 `TNS`（Topology not supported）。`topo -m`
显示组内为 `PHB`、跨组为 `SYS`，与 GPU 1→2 的能力检查拒绝一致。GPU 2 的 UUID
为 `GPU-8810ca4f-27b1-f7af-c2ab-5248d3b67bb8`，GPU 3 为
`GPU-c5f9bbcc-53cf-9ec4-3eeb-749bb3534b0c`。后续复验部署安排为：完整基线继续
使用 GPU 0、D 继续使用 GPU 2，仅将 P 从 GPU 1 迁至 GPU 3；P、D 仍各为普通
DP1×TP1，传输模式和生成配置保持原范围。服务仍需看见双方 GPU，不能只给 P 暴露
GPU 3 而隐藏 D 的 GPU 2。当时该安排尚未执行、尚未获得新的生成报告，拓扑查询成功
不代表 PD 生成验收成功。

**P 迁移准备中止（用户回传，2026-11-27）**：目录
`test/distributed/results/20261127T072458Z_pd_p_gpu3_a97071bb` 的迁移脚本退出码为 1，
原因是按 CLI 参数匹配到两个候选进程；脚本在发送 SIGTERM 前主动拒绝，没有停止
旧 P，也没有启动新 P。仅凭这些参数不能区分实际服务与可能携带相同参数的启动包装
进程。后续迁移脚本须同时匹配当前网络命名空间中 TCP 8100 的监听 PID 和 P 服务参数，
仅在得到唯一匹配时停止旧服务；仍在新的独立日志目录执行，不覆盖本次失败证据。

**部署调整就绪（用户回传，2026-11-27 07:46:44 UTC）**：修正后的迁移脚本在
`test/distributed/results/20261127T074013Z_pd_p_gpu3_0097369e` 保存日志，按 TCP 8100
监听 PID 定位并停止旧 P 5294，启动新 P 6390。用户显存信息显示 GPU 1 已空闲、GPU 3
已分配模型显存；P、D 的健康接口均返回 200、`healthy=true`，PD Router 中两者也均
健康。新 P 的启动编号为 `a268ede421fc43569f37e24280c3f548`，与 Router 登记一致；
D 的启动编号仍为 `89d80f8d1dc84262aa3d6be1eb4c4cae`。模型标识保持一致。
该健康检查只确认迁移后服务和路由就绪；当时尚无新部署生成结果，之后的 15 个 exact 用例证据见上文。

</details>

<a id="pd-v07"></a>

<details>
<summary>PD-V07｜PD 生成正确性：push、TP1→TP1、Graph/Prefix 关闭</summary>

**验收对象**：继续使用 Qwen1.5-MoE-A2.7B-Chat，P=GPU 3、D=GPU 2，各为普通
DP1×TP1；Graph 和 Prefix Cache 均关闭，不开启 D→P 回传。通过使用 `push` 的 Router
与同模型同配置的完整服务基线比较实际输出 Token，要求现有 15 个 generation 用例
全部 exact PASS、退出码 0。与 PD-V06 分开记录，使用新的运行目录。

**通过证据（用户回传，2026-11-27）**：用户回传 `push_p_tp1_d_tp1_graph0_cache0`
的退出码 0、汇总 PASS，15 个 case 均 PASS，实际输出 Token ID 的 exact 比较全部通过。
覆盖 Prompt 长度 1、128、511、512、513 的流式/非流式生成（10 个 case，各输出 8 个
Token），仅首 Token（25 输入、1 输出）、固定种子采样（25 输入、8 输出），并发 2、4，
以及携带完整历史输入的 3 轮对话。部署沿用本轮 P=GPU 3、D=GPU 2 和完整服务基线配置。

该多轮用例未开启 D→P 回传，不代表回传复用验收；单次延迟不作为性能验收。
Graph/Prefix 开启、其他并行规模、Attention DP/EP、故障注入与压力仍独立验证。
结果来源为用户服务器汇总，本地未代跑、未编译；本次输出未包含运行目录、监督进程 PID
及 Git 提交，待补充，不借用前次 pull 的目录或编号，也不因此扩大本项既定验收条件。

</details>

<a id="pd-v08"></a>

<details>
<summary>PD-V08｜真实服务生命周期：push、TP1→TP1、Graph/Prefix 关闭</summary>

**计划对应关系**：原 13 步计划的第 8 步“取消与资源释放”。本轮为复用现有部署而提前执行；原第 7 步仍为“并行模式组合”，编号不变，其余组合继续待验。

**验收对象（2026-11-27 提议的下一验证阶段）**：复用当前 Qwen1.5-MoE-A2.7B-Chat
的 P=GPU 3、D=GPU 2、普通 TP1→TP1 部署，Graph/Prefix 关闭，使用 push Router。
隔离测试期间不运行其他客户端请求；执行 `lifecycle` 的 7 个用例，要求全部 PASS、退出码 0：

- 拒绝错误启动身份和已过期请求，不修改目标请求记录。
- 登记后、P 源数据就绪、D 接收准备、传输完成四个阶段的取消；重复取消可收敛，资源占用解除。
- 客户端收到首个输出后断连，请求释放，Router 不重新发起请求。

使用独立运行目录，保存服务证据、命令、PID、日志与报告。测试模式必须与 Router 的
实际模式一致；不能仅改变测试标签。该对象不包含 GPU/rank 破坏性故障、所有在途取消
时机、失联租约恢复或压力验收，也不以正常生成 PASS 代替上述检查。

**通过证据（用户回传，2026-11-27）**：运行目录
`test/distributed/results/20261127T083126Z_pd_lifecycle_5bd2155c`。
用户先回传 7 个用例日志 PASS，随后回传 `exit_code=0` 和 `summary.md` 汇总 PASS。
`old_boot`、`expired` 均为 `rejected=true`、`target_unchanged=true`；
`announce_only`、`source_ready`、`target_ready`、`transfer_ready` 均为
`cancelled=true`、`released=true`；`client_disconnect` 为 `released=true`、`retries=0`，
请求 ID 为 `41e6275b1a1546a485eb00f602fec3f1`。共 7/7 PASS，符合本项既定通过标准。
结果来自用户服务器，本地未代跑、未编译。此次验收只覆盖上述 push TP1→TP1 场景，
不扩展到 pull、其他配置或 GPU/rank 破坏性故障；实际 Git 提交及完整报告保留在服务器，待补充归档。

</details>

<a id="pd-v09"></a>

<details>
<summary>PD-V09｜真实服务生命周期：pull、TP1→TP1、Graph/Prefix 关闭</summary>

**计划对应关系**：同属原计划第 8 步，与 PD-V08 按传输模式分别验收，不是原计划第 9 步“真实服务管理”。

**验收对象（2026-11-27 提议）**：在 PD-V08 完成后，保持相同模型、P/D GPU 和
Graph/Prefix 配置，使用 pull Router，在独立结果目录执行同一组 7 个生命周期用例。
通过标准和隔离要求同 PD-V08；模式为 pull，不能复用 push 报告作为本项验收。

**通过证据（用户回传，2026-11-27）**：用户根据本次 `pd_pull_launch` 返回的目录读取
结果，回传 `exit_code=0`、`summary.md` 汇总 PASS，7 个 case 均为 PASS。
`old_boot`、`expired` 均为 `rejected=true`、`target_unchanged=true`；
`announce_only`、`source_ready`、`target_ready`、`transfer_ready` 均为
`cancelled=true`、`released=true`；`client_disconnect` 为 `released=true`、`retries=0`，
请求 ID 为 `247c9cc69b3e4b5c8afe1be7bce8f2d5`。本次 `transfer_ready` 的交接 ID 为
`50b7a05f581d4c2b95f35626e82e5d20`，与 push 运行分别记录。

该证据来自用户服务器，本地未代跑、未编译。回传未显示具体运行目录、监督进程 PID
和 Git 提交，待补充归档，不借用 push 的目录。通过范围为本项约定的 pull TP1→TP1、
Graph/Prefix 关闭的 7 个拒绝、取消和断连用例，不扩展到其他配置或 GPU/rank 破坏性故障。

</details>

<a id="pd-v64"></a>

<details>
<summary>PD-V64｜第 8 步混合部署 pull 取消与资源释放</summary>

**用户授权范围（2026-11-28）**：暂停第 7 步后，用户同意继续第 8 步并要求服务器命令。
复用 P=普通 TP1/GPU3/8100、D=Attention DP2/EP2/GPU0,2/8200、原 pull Router=8000，
Graph/Prefix/回传关闭；full=GPU1/8300 与其 Router=8001 保留，本轮不调用 full 生成。
本项执行现有生命周期入口的 7 个用例：错误 boot、过期请求拒绝；登记后、P 源就绪、
D 接收准备、传输完成四阶段取消（含重复取消）；收到首 Token 后客户端断连且不重试。
通过标准为 7/7 PASS、子进程退出码 0，并核查服务身份/配置/worker 不变、健康空闲、
本轮新请求均释放、控制消息收尾、未调用 full 的请求和执行状态不变。

C++ 负责正式协议、配对、取消与资源管理，CUDA 负责原生计算与 KV 传输；Python
仅复用现有测试入口、后台编排、收集证据及报告。正式入口调用方式和 7 项断言保持原样。
只从 V63 已保存脚本提取白名单辅助函数定义，不执行 V63 主流程；校验源摘要，使用
V63 最新完成快照核对部署。现有生命周期脚本复制到本轮结果目录，保存摘要，避免
修改仓库源码；没有 git 更新、模型重启、编译、候选接口或第 7 步补证。

命令使用独立启动锁、公共 PD 锁、已有目录/活跃任务检查；后台记录 PID、完整命令、
stdout/stderr、退出码、GPU/CUDA/架构/提交信息及 Markdown/CSV/JSON/XLSX 报告。
不与其他客户端并行发请求。该项不包含所有在途取消时机、rank/GPU 破坏性故障或性能。
已有 TP1→TP1 的 PD-V08/V09 不重复执行。

本地 Review、Python AST 与 Bash 语法检查已完成；后台 CPU 模拟检查目录
`test/distributed/results/20261128T152319Z_pd_step8_command_cpu_481cee76`，12/12 PASS、退出码 0。
覆盖两种模式与 7 项清单、报告失败保留、未释放阻止 push、已取消但已释放的记录、
worker/full 变化、超时清理、部分报告、独立导入与避免候选依赖。未编译、未运行 GPU；
以上仅为当时代理本地检查，服务器执行证据见下。

**验收来源（用户服务器回传，2026-11-28）**：
`test/distributed/results/20261128T152653Z_pd_v64_v65_lifecycle_19cb2d3f/pull`，
`exit_code=0`、`summary.md` 为 PASS，7/7 通过。错误 boot 和过期请求均
`rejected=true`、`target_unchanged=true`；四阶段取消均 `cancelled=true`、
`released=true`；首输出后断连 `released=true`、`retries=0`，请求 ID 为
`1d413592acfd457dba276e5514e48c23`。传输完成后取消的 transfer 为
`36c7edd40ac14808afd27d0fd2824309`。

总流程的 `preflight`、`pull_lifecycle`、`pull_released_and_healthy` 均 PASS，
pull stderr 为空。本项 7 项约定范围验收成功；不代表全部在途取消时机、故障、性能或
第 7 步生成准确性通过。原 TP1→TP1 报告保留；本项已结束，不重复启动。

</details>

<a id="pd-v65"></a>

<details>
<summary>PD-V65｜第 8 步混合部署 push 取消与资源释放</summary>

**用户授权范围（2026-11-28）**：接续 PD-V64，复用同一 P/D、输入及执行配置，
只新建临时 8002 push Router。运行同样 7 个生命周期用例，模式与实际 Router 一致；
要求本组 7/7 PASS、退出码 0，服务健康空闲、身份不变、请求释放、full 未被调用。
本组与 pull 分别保存退出码及四格式报告，不能借用另一种模式的通过结论。

pull 用例出现 FAIL 但后续核查确认服务健康、资源已释放时，可以继续本组采证，
总报告保留 pull FAIL 并返回非零；若 pull 后未释放、服务不健康或身份变化则不启动本组。
清理只针对本轮拥有的测试子进程和临时 Router，不停止原 P/D/full 或 8000/8001 Router。
超时或错误均保留日志；原始 V63 结果不覆盖，第 7 步保持暂停。

后台命令、本地 12 项 CPU 检查及范围限制同 PD-V64。

**验收来源（用户服务器回传，2026-11-28）**：
`test/distributed/results/20261128T152653Z_pd_v64_v65_lifecycle_19cb2d3f/push`，
`exit_code=0`、`summary.md` 为 PASS，7/7 通过。错误 boot 和过期请求均拒绝且
目标记录不变；四阶段取消均完成释放；首输出后断连 `released=true`、`retries=0`，
请求 ID 为 `0efd1d0afe47481083fd00b4685beab8`。传输完成后取消的 transfer 为
`c65ceb6081774092bd0fdf7da13c579d`。

总流程 `push_router_ready`、`push_lifecycle`、`push_released_and_healthy`、
`temporary_process_cleanup` 均 PASS，总退出码 0；主流程、pull、push 的 stderr
均为空。Router 首次 Connection refused 后正常就绪；框架探测提示未导致本轮失败。
临时进程清理完成，原模型服务身份与健康核查通过、未调用 full 的状态保持不变。
本组与 PD-V64 合计 14/14 通过，本轮约定范围完成，不重复启动；第 7 步继续暂停，
4 个未决生成 case 保持待验，不以本轮生命周期通过代替生成准确性或完整故障验收。

</details>

<a id="pd-v10"></a>

<details>
<summary>PD-V10｜生成正确性：pull、TP1→TP1、Graph 开启 / Prefix 关闭</summary>

**计划对应关系**：原计划第 6 步的新配置；不改变 PD-V06/V07 和 PD-V08/V09 已通过范围。

**验收对象（2026-11-27 下一步安排）**：沿用同一模型、Prompt Token ID 和采样设置，
P 使用物理 GPU 3，D 使用物理 GPU 2，非 PD 对照服务使用 GPU 0；均为普通 DP1×TP1。
D 与对照服务实际开启 Decode CUDA Graph，Prefix Cache 和回传保持关闭。
复用现有 Router；服务重启后先确认健康状态及启动身份已更新，再后台运行 pull 的
15 个生成用例，保存独立结果目录。

**通过标准**：15/15 实际输出 Token ID exact PASS、退出码 0；保存配置及测试前后
原生状态，确认 D、对照服务 Graph 已启用、发生成功捕获且回放计数增加。
测试 profile 只是标签，不能代替真实 Graph 配置与执行证据。P 只做 Prefill，
不要求 P 的 Decode Graph 回放计数增加。本项不覆盖 Prefix 开启、其他并行组合、
性能或计算与传输重叠验收。

**通过证据（用户回传，2026-11-27）**：生成结果目录为
`test/distributed/results/20261127T092455Z_pd_generation_9ee24cc1`；
服务切换及 Graph 核查目录为
`test/distributed/results/20261127T091938Z_pd_graph_pull_2d2d0701`。
用户回传生成测试退出码 0、15/15 exact PASS，以及包含 Graph 核查的总退出码 0。
`graph_check.json` 中，full 为 `passed=true`、`captures=20`、`replay_increase=140`；
D 为 `passed=true`、`captures=21`、`replay_increase=161`。
本轮覆盖 1/128/511/512/513 Token 的流式与非流式、首 Token、固定种子采样、
并发 2/4 和提供完整历史的三轮对话；回传未开启，多轮输出通过不代表历史 KV 回传验收。
证据来自用户服务器，本地未代跑、未编译；具体 Git 提交及完整报告保留在服务器，待归档。
本项记录生成正确性和实际 Graph 使用，不据此推断性能提升或逐层传输重叠。

</details>

<a id="pd-v11"></a>

<details>
<summary>PD-V11｜生成正确性：push、TP1→TP1、Graph 开启 / Prefix 关闭</summary>

**计划对应关系**：同属原计划第 6 步，与 PD-V10 按传输模式分别验收。

**验收对象**：PD-V10 后保持相同模型服务、设备与 Graph/Prefix 配置，使用现有 push
Router；若复用 pull Router，则在上一轮测试完成后改为 push 并重启该 Router。
独立运行 15 个生成用例，保存新目录；通过标准同 PD-V10，另采本次 Graph 回放证据，
不能复用 pull 的报告作为 push 验收。

**通过证据（用户回传，2026-11-27）**：本次流程与 Graph 核查目录为
`test/distributed/results/20261127T093414Z_pd_graph_push_eee5da0e`，
生成测试目录为 `test/distributed/results/20261127T093414Z_pd_generation_da5b03c5`。
用户回传 15/15 exact PASS、生成测试退出码 0，以及包含 Graph 核查的总退出码 0。
`graph_check.json` 中，full 为 `passed=true`、`captures=40`、`replay_increase=140`；
D 为 `passed=true`、`captures=42`、`replay_increase=161`。
其中 `captures` 为核查时的累计计数，`replay_increase` 为本次测试前后差值；
本轮复用已开启 Graph 的模型服务和现有 push Router，未将 pull 的回放增量当作 push 证据。
覆盖相同的长度边界、流式/非流式、首 Token、固定种子、并发和三轮完整历史输出。
Prefix Cache、回传仍关闭；通过范围不扩展到 Prefix 开启、其他并行组合、回传复用或性能。
证据来自用户服务器，本地未代跑、未编译；实际 Git 提交和完整报告保留在服务器，待归档。

</details>

<a id="pd-v12"></a>

<details>
<summary>PD-V12｜生成正确性：pull、TP1→TP1、Graph/Prefix 开启</summary>

**计划对应关系与验收对象（2026-11-27）**：仍为原计划第 6 步，沿用同一模型、
Prompt Token ID 与采样设置，普通 DP1×TP1；P=GPU 3、D=GPU 2、对照=GPU 0。
三个模型服务开启 Prefix Cache 与 CUDA Graph，复用现有 pull Router 和对照 Router；
关闭 D→P 回传。保存各服务启动命令、GPU 映射、启动身份和测试前后状态。

**通过标准**：现有 15 个 generation 用例全部实际输出 Token ID exact PASS、退出码 0；
D/对照服务实际发生 Graph 捕获和回放；三个服务的 Prefix Cache 均已启用，P/对照
有实际前缀复用证据。普通 Prefill 使用命中/复用 Token 计数增量；P 的长 Prompt
准备路径也可用本次新请求的 `local_reused` 正值证明，不能只看配置开关。
D 接收外部 KV 后进行 Decode，不要求它产生本地前缀命中。

结果保存新目录，不覆盖关闭缓存的证据；上述核查失败时总流程返回非零状态。
该范围不代表所有缓存淘汰/容量场景、Attention DP/EP 前缀一致性、回传复用或性能验收。

**通过证据（用户回传，2026-11-27）**：流程目录为
`test/distributed/results/20261127T095024Z_pd_prefix_pull_8202d2ce`，生成测试目录为
`test/distributed/results/20261127T095458Z_pd_generation_34dceace`。
用户回传生成退出码 0、15/15 exact PASS，以及包含执行核查的总退出码 0。
`runtime_check.json` 的 `generation_passed`、full/p/d 的 `passed` 均为 true：

- full：`captures=20`，`replay_increase=140`，`prefix_hits_increase=9`，
  `reused_tokens_increase=3456`，`new_request_local_reused=0`。
- P：`captures=0`，`replay_increase=0`，`prefix_hits_increase=2`，
  `reused_tokens_increase=512`，`new_request_local_reused=2944`。
- D：`captures=21`，`replay_increase=161`；三个前缀复用相关指标均为 0。

P 仅执行 Prefill，本项不要求 Decode Graph 回放；D 导入外部 KV，本项不要求本地
前缀命中。两个零值均符合事先约定的验收范围。P 的统计计数与请求级复用记录分别
保留，不把它们误记为同一项计数。15 个用例覆盖既定长度边界、流式/非流式、首 Token、
固定种子采样、并发和完整历史多轮；未开启 D→P 回传，不代表回传复用验收。
证据来自用户服务器，本地未代跑、未编译；实际 Git 提交与完整报告留在服务器，待归档。

</details>

<a id="pd-v13"></a>

<details>
<summary>PD-V13｜生成正确性：push、TP1→TP1、Graph/Prefix 开启</summary>

**计划对应关系与验收对象**：原计划第 6 步。PD-V12 后保持模型服务配置，使用现有
push Router；独立运行相同 15 个 generation 用例，另采本轮 Graph 与前缀复用证据。
通过标准及范围边界同 PD-V12，不把 pull 的报告或计数增量当作 push 验收。

**通过证据（用户回传，2026-11-27）**：流程目录为
`test/distributed/results/20261127T100456Z_pd_prefix_push_4922f5ca`，生成测试目录为
`test/distributed/results/20261127T100456Z_pd_generation_dcb378fa`。
用户回传生成退出码 0、15/15 exact PASS，以及包含执行核查的总退出码 0。
`runtime_check.json` 的 `generation_passed`、full/p/d 的 `passed` 均为 true：

- full：`captures=40`，`replay_increase=140`，`prefix_hits_increase=12`，
  `reused_tokens_increase=4864`，`new_request_local_reused=0`。
- P：`captures=0`，`replay_increase=0`，`prefix_hits_increase=2`，
  `reused_tokens_increase=768`，`new_request_local_reused=3456`。
- D：`captures=42`，`replay_increase=161`；三个前缀复用相关指标均为 0。

本轮复用 PD-V12 的模型服务与现有 8002 push Router，另采测试前后增量及新请求记录；
`captures` 是累计计数，回放/前缀增量为本轮证据，不复用上一轮 pull 的统计作为通过依据。
P 的 Graph 回放为 0、D 的本地前缀命中为 0 均符合本项约定。
覆盖既定 15 个长度边界、流式/非流式、首 Token、固定种子、并发和完整历史多轮用例。
回传未开启；本项不扩展到 Graph 关闭 / Prefix 开启、其他并行组合、回传复用或性能。
结果来自用户服务器，本地未代跑、未编译；实际 Git 提交与完整报告留在服务器，待归档。

</details>

<a id="pd-v14"></a>

<details>
<summary>PD-V14｜生成正确性：pull、TP1→TP1、Graph 关闭 / Prefix 开启</summary>

**计划对应关系与验收对象**：原计划第 6 步，补齐既有
Eager/Graph × Prefix off/on × pull/push 矩阵中尚未验证的 Eager + Prefix 组合。
沿用同一模型、Prompt Token ID、采样设置及 P=GPU 3、D=GPU 2、对照=GPU 0，
均为普通 DP1×TP1；三个模型服务关闭 CUDA Graph，保持 Prefix Cache 开启，回传关闭。

**通过标准**：15 个 generation 用例全部实际输出 Token ID exact PASS、退出码 0；
保存服务配置及本轮执行证据，确认 Eager 路径、P/对照实际前缀复用。D 不要求本地前缀命中。
使用新的运行目录，不以已通过的 Graph 配置报告代替本项。

**通过证据（用户回传，2026-11-27）**：流程目录为
`test/distributed/results/20261127T101405Z_pd_eager_prefix_pull_54fffc35`，生成测试目录为
`test/distributed/results/20261127T101859Z_pd_generation_52018cc1`。
用户回传生成退出码 0、15/15 exact PASS，以及包含执行核查的总退出码 0。
`runtime_check.json` 的 `generation_passed`、full/p/d 的 `passed` 均为 true；
三个服务均为 `graph_enabled=false`、`captures=0`、`replay_increase=0`：

- full：`eager_decode_increase=140`，`prefix_hits_increase=9`，
  `reused_tokens_increase=3456`，`new_request_local_reused=0`。
- P：`eager_decode_increase=0`，`prefix_hits_increase=2`，
  `reused_tokens_increase=512`，`new_request_local_reused=2944`。
- D：`eager_decode_increase=161`；三个前缀复用相关指标均为 0。

P 仅执行 Prefill，不要求 Decode 计数增加；D 导入外部 KV，不要求本地前缀命中。
P 的原生前缀统计与请求级复用记录分别保留，不合并成同一计数。
本轮重启三个模型服务以关闭 Graph，保留原 GPU 映射及现有 Router；执行证据单独采集。
15 个用例覆盖既定长度边界、流式/非流式、首 Token、固定种子、并发和完整历史多轮。
回传未开启，本项不代表 D→P 复用、其他并行组合、缓存压力或性能验收。
证据来自用户服务器，本地未代跑、未编译；服务器实际 Git 提交待补充，完整报告待归档。

</details>

<a id="pd-v15"></a>

<details>
<summary>PD-V15｜生成正确性：push、TP1→TP1、Graph 关闭 / Prefix 开启</summary>

**计划对应关系与验收对象**：原计划第 6 步，PD-V14 后保持模型服务配置，使用现有
push Router；独立运行 15 个 generation 用例，另采 Eager 配置和前缀复用证据。
通过标准与范围边界同 PD-V14，pull/push 分别验收。

**通过证据（用户回传，2026-11-27）**：流程目录为
`test/distributed/results/20261127T102733Z_pd_eager_prefix_push_45ab68f6`，生成测试目录为
`test/distributed/results/20261127T102733Z_pd_generation_d53f2af8`。
用户回传生成退出码 0、15/15 exact PASS，以及包含执行核查的总退出码 0。
`runtime_check.json` 的 `generation_passed`、full/p/d 的 `passed` 均为 true；
三个服务均为 `graph_enabled=false`、`captures=0`、`replay_increase=0`：

- full：`eager_decode_increase=140`，`prefix_hits_increase=12`，
  `reused_tokens_increase=4736`，`new_request_local_reused=0`。
- P：`eager_decode_increase=0`，`prefix_hits_increase=2`，
  `reused_tokens_increase=768`，`new_request_local_reused=3584`。
- D：`eager_decode_increase=161`；三个前缀复用相关指标均为 0。

本轮复用 PD-V14 的模型服务和现有 8002 push Router，保持普通 DP1×TP1、P=GPU 3、
D=GPU 2、对照=GPU 0；独立采集本轮计数增量和新请求记录，不复用 pull 结果作为通过依据。
P 只执行 Prefill，Decode 计数不增加；D 导入外部 KV，不要求本地前缀命中。
P 的原生前缀统计与请求级复用记录分别保留，不合并成同一计数。
15 个用例覆盖既定长度边界、流式/非流式、首 Token、固定种子、并发和完整历史多轮。
回传未开启；本项不代表 D→P 复用、其他并行组合、缓存压力或性能验收。
证据来自用户服务器，本地未代跑、未编译；服务器实际 Git 提交待补充，完整报告待归档。

</details>

<a id="pd-v16"></a>

<details>
<summary>PD-V16｜第 7 步准备：非 PD TP2 离线基线</summary>

**约定范围（2026-11-27）**：用户同意按四卡实际拓扑逐项验证。完整服务先使用物理
GPU 1、3，普通 DP1×TP2，关闭 Graph/Prefix 和回传，模型、Prompt ID、采样及 EOS
设置保持既有测试约定。TP 组内跨 NUMA，需实际执行确认通信可用。
15 个基线 case 共保存 21 次请求和输出，包含并发与三轮完整历史对话。
输出完整、退出码 0、实际 TP2/NCCL 执行证据齐全后，本项才可验收；基线录制不等于 PD exact 通过。

**服务器验收证据（用户回传，2026-11-27）**：

- 部署与核查目录：`test/distributed/results/20261127T110624Z_pd_tp2_reference_c16a8cfe`。
- 录制目录：`test/distributed/results/20261127T111045Z_pd_generation_ce70244e`。
- 15/15 基线用例 PASS，录制退出码及包括 TP2/NCCL 核查的总退出码均为 `0`。
  覆盖 Prompt 长度 1、128、511、512、513 的流式/非流式输出、首 Token、固定种子采样、
  并发 2/4 及三轮完整历史请求；保存 21 次实际请求的输出。
- `runtime_check.json` 的 `passed=true`，`generation_exit_code=0`，
  `nccl_calls_increase=[3864,3864]`；正式 TP2 模型生成及两个 rank 的 NCCL 调用均有证据。
- 已生成完整基线：
  `test/distributed/results/20261127T111045Z_pd_generation_ce70244e/reference.json`，
  部署目录的 `reference.path` 指向该文件，供同配置 PD-V17 使用。

本次只验收 GPU 1、3 上、Graph/Prefix/回传关闭的非 PD TP2 基线录制与组内通信。
不代表 P=[0,2] 的 TP 组、TP2→TP2 KV 交接或 PD 输出 exact 已通过，也不代表性能验收。
依据为用户服务器回传，本地未代跑；服务器实际 Git 提交待从本次部署目录补充。

**实现与验证边界**：Python 测试入口新增 `--record-reference` 和 `--reference-record`，
通过原有正式 HTTP Router/完整服务录制，再对同配置 D 的输出进行 exact 比较。
基线关联模型、TP/DP、Graph、Prefix、KV 存储/分页配置，保存完整请求、响应及部署证据。
核心推理、路由和 KV 传输仍使用现有 C++/CUDA，不修改第三方代码。
本地完成代码 Review、语法/差异检查；8 个纯 Python 基线文件单测通过，报告位于
`test/distributed/results/20261127T104503Z_pd_reference_unit_53f88a30`。
这些单测模拟部署证据，验证文件往返、TP 不匹配、未完成/报告错误、请求不匹配、重复读取、
服务重启和失败录制拒绝，不加载原生扩展、不执行 GPU，不替代服务器验收。本地未编译。
运行顺序与参数见[四卡第 7 步说明](../docs/pd_disaggregation/TESTING.md#四卡机器的第-7-步先录制基线再执行-pd)。

</details>

<a id="pd-v17"></a>

<details>
<summary>PD-V17｜第 7 步：pull、TP2→TP2、Graph/Prefix 关闭</summary>

**约定范围（2026-11-27）**：普通 DP1×TP2 → DP1×TP2，P 的 rank 0/1 分别在物理
GPU 0、2，D 的 rank 0/1 分别在 GPU 1、3。相同头分片按 0→1、2→3 传输；
P、D 各自 TP 组内通信也须通过实际执行验证。不能按 P=[0,1]、D=[2,3] 部署，
该组合所需的跨组 GPU 对不支持当前直接 P2P 传输。

先取得 PD-V16 的完整 TP2 基线并停止完整服务，再将四卡分配给 P、D。
用同一 15 个生成 case 与离线基线逐 Token exact 比较，并确认实际 TP2 rank、Eager 模式、
Prefix 关闭及 KV 传输执行证据；任一功能故障或 exact 差异仍判 FAIL。
**服务器验收证据（用户回传，2026-11-27）**：

- 部署与核查目录：`test/distributed/results/20261127T112413Z_pd_tp2_pull_8ef60e43`。
- 生成对照目录：`test/distributed/results/20261127T112756Z_pd_generation_69ce6efa`。
- 离线基线：`test/distributed/results/20261127T111045Z_pd_generation_ce70244e/reference.json`，
  即 PD-V16 已验收的完整 TP2 输出；本次未同时保留完整模型服务占卡。
- 15/15 exact PASS，生成退出码及包括 TP/NCCL、KV 传输核查的总退出码均为 `0`。
  覆盖 Prompt 长度 1、128、511、512、513 的流式/非流式输出、首 Token、固定种子采样、
  并发 2/4 及三轮完整历史请求；每个实际输出 Token ID 与基线一致。
- `runtime_check.json` 中 P 的 `nccl_calls_increase=[504,504]`，
  D 的 `nccl_calls_increase=[3864,3864]`；P、D 的 `passed` 均为 `true`。
- D 的传输增量为 `completed_batches=1008`、`copied_bytes=1290338304`；
  `transfer.passed=true`，总 `passed=true`，确认正式路径发生实际 KV 传输。

本次只验收上述四卡部署、Graph/Prefix/回传关闭的 TP2→TP2 pull；不是由 TP1 或逻辑
分片 IPC 结果推定。多轮用例传入完整历史，不代表 D→P 回传复用；push、其他执行配置、
故障、压力、性能及计算/传输重叠独立验收。依据为用户服务器回传，本地未代跑；
服务器实际 Git 提交待从本次部署目录补充。

当前拓扑无法覆盖独占 GPU 的 TP1↔TP2 直接交接及任意 DP 配对，TP2↔TP4 还超出四卡数量；
这些范围保留待验，不通过修改正式传输后端或测试中转规则来绕过限制。

</details>

<a id="pd-v18"></a>

<details>
<summary>PD-V18｜第 7 步：push、TP2→TP2、Graph/Prefix 关闭</summary>

**约定范围（2026-11-27）**：沿用 PD-V17 的模型和物理 GPU 分配，P=[0,2]、D=[1,3]，
两端普通 DP1×TP2，关闭 Graph/Prefix、回传和自定义 AllReduce。复用现有 P/D，
通过已配置为 push 的 Router 发起请求，仍使用 PD-V16 的完整 TP2 离线基线。

**通过标准**：15 个生成用例全部 exact PASS，生成和核查总退出码为 0；确认两端实际
rank、执行配置与启动身份，P/D 各 rank 的 NCCL 调用有增量，P 端有实际推送的
完成批次及字节增量。记录本轮测试前后计数，不将 pull 遗留计数当作 push 证据。
保存独立日志、生成报告和部署/传输证据；出现功能故障或 exact 差异仍判 FAIL。

**服务器验收证据（用户回传，2026-11-27）**：

- 部署与核查目录：`test/distributed/results/20261127T114107Z_pd_tp2_push_77d55ec5`。
- 生成对照目录：`test/distributed/results/20261127T114107Z_pd_generation_9e1e6bf8`。
- 复用 PD-V16 的离线基线：
  `test/distributed/results/20261127T111045Z_pd_generation_ce70244e/reference.json`。
  通过已有 `8002` push Router 使用同一 P/D 部署，未额外启动完整模型服务占卡。
- 15/15 exact PASS，生成退出码及包括 TP/NCCL、push 传输核查的总退出码均为 `0`。
  覆盖 Prompt 长度 1、128、511、512、513 的流式/非流式输出、首 Token、固定种子采样、
  并发 2/4 及三轮完整历史请求；实际输出 Token ID 与完整 TP2 基线一致。
- `runtime_check.json` 中 P 的 `nccl_calls_increase=[504,504]`，
  D 的 `nccl_calls_increase=[3864,3864]`；P、D 的 `passed` 均为 `true`。
- 推送统计来自 P 端（`transfer.side="p"`）：本轮增量为 `completed_batches=1008`、
  `copied_bytes=1290338304`，`transfer.passed=true`、总 `passed=true`。
  该结果没有将 D 端上一轮 pull 的累计传输计数作为本轮 push 证据。

本次只验收上述四卡部署、Graph/Prefix/回传关闭的 TP2→TP2 push。多轮用例携带完整
历史，不代表 D→P 回传复用；其他执行配置、异构 TP、故障、压力、性能与计算/传输
重叠仍独立验收。依据为用户服务器回传，本地未代跑；服务器实际 Git 提交待从
本次部署目录的 `git_commit.txt` 补充。当前状态见主表。

</details>

<a id="pd-v19"></a>

<details>
<summary>PD-V19｜第 7 步准备：非 PD TP2 离线基线，Graph 开启 / Prefix 关闭</summary>

**约定范围（2026-11-27 后续验证安排）**：完整服务使用物理 GPU 1、3，普通
DP1×TP2，开启 Decode CUDA Graph，关闭 Prefix Cache、回传与自定义 AllReduce。
模型、固定 Prompt Token ID、采样、分页大小及容量沿用前一组 TP2 配置。
确认现有请求和控制任务已经结束后，停止占用 GPU 1、3 的 D 及其原生子进程，
P 和 Router 保持运行；完整服务通过现有 `8001` 对照 Router 录制基线。
验证命令从现有服务启动信息恢复内部 Token，不要求 SSH 重连后保留旧终端变量，
不打印 Token 内容。新建独立结果目录，保留此前的 Eager 基线及报告。

**通过标准**：原有 15 个完整服务用例录制成功，生成完整的 `reference.json`；
确认普通 TP2 的实际 rank 和设备、Graph 开启、Prefix 关闭及启动身份未变化。
两个 rank 均需有本轮 Graph 捕获、回放及 NCCL 调用增量，录制和总退出码均为 0。
保存原生命令、PID、标准输出/错误、退出码、部署快照、运行核查及生成报告。

本项是基线录制与 Graph/NCCL 执行核查，不报告 PD exact 通过；只有该基线通过后，
才停止完整服务并恢复同配置 D，分别验收 TP2→TP2 pull/push。

**首次启动失败证据（用户回传，2026-11-27）**：

- 目录：`test/distributed/results/20261127T115358Z_pd_tp2_graph_reference_38245d65`。
- 总退出码 `1`，`AttributeError: module 'os' has no attribute 'pidfd_open'`。
  启动编排脚本直接依赖了该 Python 环境没有的接口，在发送 SIGTERM 之前退出。
  此次 D 尚未停止，完整 Graph TP2 服务及 15 个基线用例均未启动；显存占用不能
  作为已经完成服务切换的证据。该结果不影响 PD-V16～V18 已验收范围。
- 后续兼容命令先校验 D 的 PID、`/proc` 启动时间、监听端口和服务启动身份，再用
  `os.kill(pid, signal.SIGTERM)` 停止 D，保留原有原生进程树退出等待与测试判定。
  从失败目录复制脚本到新运行目录后仅替换该段，不覆盖原失败日志，也不手工提前 kill。
- 当时兼容命令仅做静态替换检查与 Python 语法检查；本地未发送信号、未编译或
  运行 GPU 测试。后续服务器复验结果见下文，原失败证据保留。

**复验通过证据（用户回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T120109Z_pd_tp2_graph_reference_a2084106`。
- 录制目录：`test/distributed/results/20261127T120542Z_pd_generation_b0b6e70d`。
- 后续基线：`test/distributed/results/20261127T120542Z_pd_generation_b0b6e70d/reference.json`。
  用户回传了 `reference.path`；录制退出码 `generation_exit_code=0`，编排总退出码 `0`，
  汇总为 `TP2 Graph 基线：PASS`。
- 日志确认已停止旧 D（PID `13200`），在物理 GPU 1、3 启动完整 Graph TP2 服务；
  P 和 Router 保持运行，随后通过现有对照 Router 录制基线。
- 两个 rank 均为 `capture_increase=20`、`replay_increase=140`、
  `nccl_calls_increase=4344`，各 rank 及总 `passed` 均为 `true`。

本次验收范围为非 PD TP2 Graph 基线录制及两个 rank 的实际 Graph/NCCL 执行核查。
依据为用户服务器回传，本地未代跑；该基线自身不代表 PD exact 通过，同配置 pull、
push 分别见 [PD-V20](#pd-v20)、[PD-V21](#pd-v21) 的验收证据，其他部署组合仍独立待验。
实际服务器 Git 提交待从本次编排目录的 `git_commit.txt` 补充。
当前状态见主表。

</details>

<a id="pd-v20"></a>

<details>
<summary>PD-V20｜第 7 步并行组合：pull、TP2→TP2、D Graph 开启 / Prefix 关闭</summary>

**约定范围（2026-11-27）**：P 使用物理 GPU 0、2，普通 DP1×TP2，保持现有
Eager Prefill；D 使用物理 GPU 1、3，普通 DP1×TP2，开启 Decode CUDA Graph。
双方关闭 Prefix Cache、回传与自定义 AllReduce，复用端口 8000 的 pull Router。
完整服务基线使用 [PD-V19](#pd-v19) 的 `reference.json`，与 D 的模型、TP、Graph、
Prefix 及分页配置一致；原 15 个生成用例和 21 条请求均走正式入口。

**切换要求**：确认服务空闲、基线完整、完整服务的 PID/启动时间/启动身份及
原生进程树后，用 SIGTERM 停止 GPU 1、3 上的完整服务；等待原生子进程退出，
再启动 D。P 和 Router 保持运行，不要求 `os.pidfd_open`。D 及 Router 确认新
启动身份后才提交测试；新建独立结果目录，保留基线与历史日志。

**通过标准**：15 个实际输出 Token ID 对照均为 exact PASS，生成退出码为 0；
P/D 每个 rank 均有本轮 NCCL 调用增量，D 每个 rank 均有 Graph 捕获与回放增量；
D 端本轮 `completed_batches` 和 `copied_bytes` 增量均大于 0。前后部署配置与
启动身份保持一致，综合退出码为 0。保存生成报告及实际执行证据。

本项 Python 脚本只负责部署编排、调用既有测试入口与核查证据；推理、调度和
KV 传输继续使用正式 C++/CUDA 路径。命令已做静态 Review 和语法检查，本地
未编译、未启动服务或发送进程信号。

**验证证据（用户服务器回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T121407Z_pd_tp2_graph_pull_881d9ec3`。
- 生成目录：`test/distributed/results/20261127T121900Z_pd_generation_2e79bbf1`。
- 基线：`test/distributed/results/20261127T120542Z_pd_generation_b0b6e70d/reference.json`。
- 日志确认停止完整服务（PID `14718`）并在物理 GPU 1、3 启动 Graph TP2 D；
  P 和 Router 保持运行。生成退出码和编排总退出码均为 `0`，15/15 用例均为
  exact PASS，比较对象为实际输出 Token ID。
- 覆盖 Prompt 长度 1、128、511、512、513 的流式/非流式、仅首 Token、固定种子
  采样、并发 2/4 及三轮完整历史；多轮用例不代表已开启 D→P 回传复用。
- P 的 `nccl_calls_increase=[504,504]`，D 的 `nccl_calls_increase=[4368,4368]`；
  D 的 `capture_increase=[21,21]`、`replay_increase=[161,161]`，P/D `passed=true`。
- 拉取证据来自 D 端本轮增量（`side="d"`）：`completed_batches=1008`、
  `copied_bytes=1290338304`，传输及综合 `passed=true`。

本次只验收上述四卡部署、P Eager / D Graph、Prefix/回传关闭的 TP2→TP2 pull。
同配置 push 另见 [PD-V21](#pd-v21)；异构 TP、回传、压力、故障与性能分别保留待验，未据此宣称计算与
传输重叠或加速。依据为用户服务器回传，本地未代跑；实际服务器 Git 提交待从
本次编排目录的 `git_commit.txt` 补充。当前状态见主表。

</details>

<a id="pd-v21"></a>

<details>
<summary>PD-V21｜第 7 步并行组合：push、TP2→TP2、D Graph 开启 / Prefix 关闭</summary>

**约定范围（2026-11-27）**：沿用 [PD-V20](#pd-v20) 的四卡部署，P=[0,2]、D=[1,3]，
双方为普通 DP1×TP2。P 使用 Eager Prefill，D 开启 Decode CUDA Graph；Prefix Cache、
回传、自定义 AllReduce 关闭。复用现有端口 8002 的 push Router 与 P/D，不重启模型。
以 [PD-V19](#pd-v19) 的离线基线执行原 15 个正式入口生成用例（共 21 条请求），
沿用固定 Prompt Token ID 和采样配置，D 的模型/TP/Graph/Prefix/分页配置必须与基线一致。

**通过标准**：15/15 实际输出 Token ID 对照均为 exact PASS，生成退出码为 0；
P/D 两个 rank 均有本轮 NCCL 调用增量，D 两个 rank 均有本轮 Graph 回放增量。
允许复用已捕获的 Graph，但各 rank 必须存在有效捕获记录；分别保存捕获累计值、
捕获增量和回放增量，不强制为了验证重新捕获。推送证据取 P 端本轮
`completed_batches` 和 `copied_bytes` 的正增量，不能引用 D 端上一轮 pull 的计数。
前后部署配置和启动身份不变，综合退出码为 0；生成报告及原生执行证据归入新目录。

Python 脚本只负责读取服务信息、调用已有正式测试入口与核查证据，核心流程仍由
C++/CUDA 实现。命令从现有 Router 启动信息恢复内部 Token，不要求旧 SSH 环境变量，
不输出 Token。已做静态 Review、Python 语法和 shell 语法检查；本地未编译或运行
GPU 测试，实际执行证据来自下列用户服务器回传。

**验证证据（用户服务器回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T122616Z_pd_tp2_graph_push_a8fc8797`。
- 生成目录：`test/distributed/results/20261127T122617Z_pd_generation_9fb03ddd`。
- 基线：`test/distributed/results/20261127T120542Z_pd_generation_b0b6e70d/reference.json`。
- 日志确认复用现有 P、D 和端口 8002 的 push Router，未重启模型服务。
  生成退出码和编排总退出码均为 `0`，15/15 用例均为 exact PASS，比较对象为实际输出 Token ID。
- 覆盖 Prompt 长度 1、128、511、512、513 的流式/非流式、仅首 Token、固定种子
  采样、并发 2/4 及三轮完整历史；多轮用例不代表已开启 D→P 回传复用。
- P 的 `nccl_calls_increase=[504,504]`，D 的 `nccl_calls_increase=[4368,4368]`。
  D 的 `capture_increase=[21,21]`、累计 `captures=[42,42]`、
  `replay_increase=[161,161]`；P/D 的 `passed` 均为 `true`。
- 推送证据来自 P 端本轮增量（`side="p"`）：`completed_batches=1008`、
  `copied_bytes=1290338304`；传输及综合 `passed=true`。

本次只验收上述四卡部署、P Eager / D Graph、Prefix/回传关闭的 TP2→TP2 push。
其他配置、异构 TP、回传、压力、故障与性能分别保留待验，未据此宣称计算与传输
重叠或加速。依据为用户服务器回传，本地未代跑；实际服务器 Git 提交待从本次
编排目录的 `git_commit.txt` 补充。当前状态见主表。

</details>

<a id="pd-v22"></a>

<details>
<summary>PD-V22｜第 7 步准备：非 PD TP2 离线基线，Graph/Prefix 均开启</summary>

**约定范围（2026-11-27）**：在物理 GPU 1、3 上启动普通 DP1×TP2 完整服务，
开启 Decode CUDA Graph 和 Prefix Cache，关闭回传与自定义 AllReduce；模型、
固定 Prompt Token ID、采样、EOS、分页大小和 KV 容量沿用前轮。通过现有端口
8001 的完整服务 Router 录制 15 个用例、21 条请求，供后续同配置 PD 对照使用。

**切换要求**：使用独立编排脚本，不再依赖历史脚本的逐字替换；检查 Python
语法，在新的独立目录保存本轮脚本，不覆盖旧脚本及日志。核对 D 服务
身份、设备、Graph/Prefix 配置、空闲状态和进程树后，仅向 D 主进程发送 SIGTERM；
等待原生子进程退出后，再在同两张卡启动完整服务。保留 P=[0,2] 和所有 Router，
不依赖 `os.pidfd_open`，不强制 kill。内部 Token 从 D 的启动信息恢复，不输出密钥。

**通过标准**：15 个完整服务用例 PASS，录制与编排总退出码为 0；两个 rank 的
Graph 捕获、回放、NCCL 调用、前缀命中和复用 Token 数均有本轮正增量。
基线包含全部 21 条请求、完成标识、与本轮服务一致的配置和匹配的报告摘要；
服务配置、启动身份在录制前后不变。保存原始生成报告、前后服务证据、
`runtime_check.json`，全部检查通过才写出 `reference.path`。

实现边界：Python 只负责部署编排、录制与证据检查；模型计算、缓存与调度仍由
正式 C++/CUDA 流程执行。首次命令在本地模板上做过脚本生成、Python AST、shell
语法及差异 Review；这不能证明服务器历史脚本与模板逐字一致。本地未编译、
未运行 GPU 测试或发送进程信号。当前状态见主表。
本项仅验收非 PD 基线与实际执行路径，不代表同配置 PD exact 通过；后续 pull、
push、其他组合、回传与性能分别验收。

**准备失败证据（用户回传，2026-11-27）**：

- 替换生成器预期找到 `assert state['enabled'] and not state['prefix_cache']['enabled']`
  一次，实际匹配为 0，报“旧脚本与预期不符；未启动任务或停止服务”。
- 失败发生在生成本轮脚本期间，尚未进入后台启动与服务切换；本次命令未停止 D，
  未启动完整服务或 15 个基线用例。这是编排命令依赖历史脚本文字导致的准备失败，
  不能据此判断 TP2、Graph 或 Prefix 功能失败，也不影响 PD-V01～V21 的既有验收。
- 后续使用独立脚本重新准备，不通过删除匹配检查或盲目放宽替换来继续执行。
  用户尚未提供本次目录路径及独立日志文件，现有证据为终端回传。

**修正命令（2026-11-27）**：已准备完整独立编排脚本，仅复用仓库正式录制入口及
原固定 Prompt 数据；不读取或替换历史运行脚本。增加切换锁防止本脚本重复并行
切换，检查 P/D 的实际设备和执行配置、端口监听者、PID 启动时间、服务启动身份
与空闲状态，确认 D 原生进程树退出后才启动完整服务。仍使用新日志目录、后台
运行与退出码记录，保持原验收标准。独立脚本与包装命令已完成静态 Review、
Python AST 与 shell 语法检查；本地未执行编排、发送信号、编译或运行 GPU 测试，
服务器复验结果见下文，首次准备失败证据保留。

**复验通过证据（用户服务器回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T124222Z_pd_tp2_prefix_reference_47bbafab`。
- 录制目录：`test/distributed/results/20261127T124645Z_pd_generation_e2766d6d`。
- 后续基线：`test/distributed/results/20261127T124645Z_pd_generation_e2766d6d/reference.json`，
  用户已回传对应 `reference.path`。
- 日志确认停止旧 D（PID `15125`），在 GPU 1、3 启动 Graph+Prefix 完整 TP2 服务；
  P 和 Router 保持运行。15/15 基线用例均为 PASS，包含流式/非流式、固定种子、
  并发 2/4 和三轮完整历史；录制与编排总退出码均为 `0`。
- 两个 rank 均为 `capture_increase=20`、`replay_increase=140`、
  `nccl_calls_increase=4344`、`prefix_hits_increase=9`、`reused_tokens_increase=3456`。
  以上为各 rank 的本轮增量，不将两个 rank 的同一逻辑 Token 复用累计为两倍。
- 各 rank 的 `passed=true`；`archive_complete=true`，综合 `passed=true`。

本次验收非 PD TP2 Graph/Prefix 基线录制及实际执行核查，不代表同配置 PD exact
或 D→P 回传通过。下一轮使用此基线进行对应 PD 对照；其他部署、压力、故障与
性能分别验收。依据为用户服务器回传，本地未代跑；实际服务器 Git 提交待从
本次编排目录的 `git_commit.txt` 补充。当前状态见主表。

</details>

<a id="pd-v23"></a>

<details>
<summary>PD-V23｜第 7 步并行组合：TP2→TP2 pull，P/D Prefix 开启，P Eager / D Graph</summary>

**约定范围（2026-11-27）**：P 使用物理 GPU 0、2，普通 DP1×TP2、Eager 和
Prefix Cache；D 使用 GPU 1、3，普通 DP1×TP2、Decode CUDA Graph 和 Prefix Cache。
复用 8000 pull Router，回传和自定义 AllReduce 保持关闭。以 PD-V22 的
`test/distributed/results/20261127T124645Z_pd_generation_e2766d6d/reference.json`
作为离线对照；D 的模型、TP、Graph/Prefix、KV 布局及页大小须与基线一致，
固定 Prompt、采样、EOS 和输出长度沿用正式 15 个生成用例。

**切换要求**：独立脚本先核对 PD-V22 完整基线、当前 full/P 配置、端口监听者、
启动身份、空闲状态、原生进程树和可见 GPU 顺序。向已确认的旧 full、P 主进程
发送 SIGTERM，等待其原生子进程退出后，启动开启 Prefix 的新 P、D；不依赖
`pidfd_open`，不强杀，不修改历史脚本或报告。保持 Router 进程，等待其更新服务
启动身份。后台运行，独立结果目录保存命令、PID、日志和最终退出码；内部 Token
从已有服务恢复，不打印密钥。

**通过标准**：正式生成入口 15/15 exact PASS，生成与编排总退出码为 0，保存
Markdown/CSV/JSON/XLSX 报告；测试前后服务配置与启动身份不变。P/D 各 rank
NCCL 调用有正增量，D 各 rank Graph 捕获和回放有正增量，D 端拉取的完成批次
与字节数有正增量。P 前缀复用须有实际证据：各 rank 原生复用计数有正增量，
或本轮新交接请求的 `local_reused` 为正；分别保存原生计数及请求证据，不重复
累计 TP rank 的同一逻辑 Token。D 接收 P 的 KV，不要求 D 原生前缀命中增加。

实现边界：Python 仅负责服务器部署编排、调用现有生成测试及证据检查；核心
推理、调度、缓存和传输仍使用正式 C++/CUDA 实现。已完成静态 Review、Python AST
和 Shell 语法检查；本地未编译、未执行服务切换或 GPU 测试。本项不覆盖 D→P
回传、其他并行模式、压力、故障或性能，当前状态见主表。

**通过证据（用户服务器回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T125754Z_pd_tp2_prefix_pull_ca741983`。
- 生成目录：`test/distributed/results/20261127T130159Z_pd_generation_0a6a580d`。
- 用户回传 15/15 exact PASS，覆盖 Prompt 长度 1、128、511、512、513 的流式与
  非流式生成、首 Token、固定种子采样、并发 2/4 和三轮完整历史。生成退出码与
  编排总退出码均为 `0`，`generation_passed=true`，综合 `passed=true`。
- P 两个 rank 均为 NCCL 调用增加 `504` 次、原生前缀命中增加 `2` 次、复用
  `512` Token；Graph 捕获与回放增量为 `0`，符合 Eager 配置。服务级新请求
  `local_reused=2944`，单独保留，不重复累计两个 TP rank 的同一逻辑 Token。
- D 两个 rank 均为 NCCL 调用增加 `4368` 次、Graph 捕获增加 `21` 次、回放增加
  `161` 次。原生前缀命中、复用计数及请求 `local_reused` 均为 `0`；D 接收 P 的
  KV，符合本项约定，不据此判定前缀功能失败。
- D 端本轮完成拉取 `1008` 个批次、`1290338304` 字节；P、D、transfer 各项
  `passed=true`。前后实际执行证据由本轮 `runtime_check.json` 与服务快照保存。

本次仅验收上述 TP2 pull/Graph/Prefix 组合，不扩大为全部并行组合或 D→P 回传
验收；本轮多轮请求仍提供完整历史。下一步复用当前 P/D 与 8002 push Router
验证同配置推送。依据为用户回传，本地未代跑；服务器实际 Git 提交仍待从本轮
`git_commit.txt` 补充。当前状态见主表。

</details>

<a id="pd-v24"></a>

<details>
<summary>PD-V24｜第 7 步 TP2→TP2 push / Graph+Prefix</summary>

**范围与部署**：复用 PD-V23 已通过的部署，P=[0,2]、D=[1,3]，两端均为
普通 DP1×TP2、Prefix 开启，P 使用 Eager，D 使用 Graph。使用现有 8002 push
Router，不停止或重启任何模型服务。回传保持关闭；离线对照使用 PD-V22 的
`test/distributed/results/20261127T124645Z_pd_generation_e2766d6d/reference.json`。

**通过标准**：正式生成入口 15/15 exact PASS，生成及编排退出码为 0，保存
Markdown/CSV/JSON/XLSX 用例报告。测试前后配置、模型标识及服务启动身份不变；
P/D 各 rank 的 NCCL 调用有正增量；D 已有有效 Graph 捕获且本轮各 rank 回放
有正增量，允许复用此前捕获的 Graph。P 保持 Eager，Graph 捕获/回放不得增加。
P 前缀复用须有各 rank 原生复用增量或本轮请求 `local_reused` 证据，不重复累计
TP rank 的同一逻辑 Token。P 端本轮推送的完成批次与字节数须有正增量；
D 接收远端 KV，不要求 D 原生前缀命中增加。

**实现与执行边界**：Python 只编排现有生成测试与收集证据，核心推理、调度、
缓存和传输仍走正式 C++/CUDA 路径。命令自动从现有 Router 恢复内部 Token，
不输出密钥；后台执行，使用独立运行目录保存命令、PID、日志、快照与最终退出码。
已完成静态 Review、Python AST 和 Shell 语法检查；本地未编译、未运行 GPU 测试。
本项不覆盖 D→P 回传、其他并行模式、压力、故障或性能。当前状态见主表。

**通过证据（用户服务器回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T131334Z_pd_tp2_prefix_push_8e6734f9`。
- 生成目录：`test/distributed/results/20261127T131334Z_pd_generation_4f2bb1bd`。
- 15/15 正式入口用例均为 exact PASS；覆盖 Prompt 长度 1、128、511、512、513
  的流式/非流式生成、仅首 Token、固定种子采样、并发 2/4 及三轮完整历史。
  生成退出码及编排总退出码均为 `0`，`generation_passed=true`、综合 `passed=true`。
- P 两个 rank 均为 NCCL 增加 `504` 次、前缀命中增加 `2` 次、原生复用增加
  `768` Token，Graph 捕获及回放增量为 `0`，符合 Eager 配置。服务级本轮新请求
  `local_reused=3328`，与原生统计分别记录，不把 TP rank 的同一逻辑 Token 重复累计。
- D 两个 rank 均为 NCCL 增加 `4368` 次、Graph 捕获增加 `21` 次（累计各 `42` 次）、
  回放增加 `161` 次；D 前缀命中、原生复用及本轮请求 `local_reused` 均为 `0`。
  D 接收远端 KV，符合本项约定，不据此判定前缀功能失败。
- 实际推送取 P 端本轮增量（`side="p"`）：完成 `1008` 个传输批次、
  `1290338304` 字节；P、D、transfer 各项 `passed=true`。

本次仅验收上述四卡部署的 TP2 push、P Eager / D Graph、双端 Prefix 组合。
本轮多轮请求提供完整历史，不代表 D→P 回传通过；其余并行模式、压力、故障及
性能独立验收。依据为用户回传，本地未代跑。服务器实际 Git 提交仍待从本轮
`git_commit.txt` 补充；Graph 关闭 / Prefix 开启的 TP2 基线见 PD-V25，后续
对应 pull/push 分别验收。当前状态见主表。

</details>

<a id="pd-v25"></a>

<details>
<summary>PD-V25｜第 7 步准备：TP2 Eager+Prefix 离线基线</summary>

**范围**：为 TP2→TP2 的 Graph 关闭 / Prefix 开启组合录制非 PD 基线。
在物理 GPU 1、3 运行普通 DP1×TP2 完整服务，关闭 CUDA Graph、自定义 AllReduce
和回传，开启 Prefix；模型、固定 Prompt ID、采样、EOS、页大小与 KV 容量沿用
此前配置。经现有 8001 Router 执行 15 个基线 case，保存 21 条实际请求与响应。

**切换边界**：核对 PD-V24 的成功记录及当前 P/D 配置、启动身份、设备、空闲状态
和 D 原生进程树后，只向 8200 的 D 主进程发送 SIGTERM；等其子进程退出，才在
同两张卡启动 8300 完整服务。P=[0,2] 与 Router 保持运行；不依赖 `pidfd_open`，
不强杀。后台执行并使用独立目录，保存脚本、完整命令、PID、日志和退出码。
基线录制结束后保留完整服务，后续 PD 切换另行执行；不覆盖历史基线与脚本。

**通过标准**：15/15 完整服务用例 PASS，生成与编排退出码为 0，保存
Markdown/CSV/JSON/XLSX 报告；两个 rank 均有本轮 Eager Decode、NCCL 调用、
前缀命中和复用 Token 正增量，Graph 捕获/回放不增加。基线完成标识、21 条记录、
报告摘要及实际服务配置匹配；完整服务录制前后配置与启动身份不变，P 未重启或
更改配置。全部通过才生成 `reference.path`。本项不是 PD 输出 exact 验收。

**实现边界**：Python 只负责服务切换编排、调用现有正式测试入口及核查证据；
计算、调度、KV 缓存及通信仍使用 C++/CUDA。新命令为完整独立脚本，不依赖服务器
历史脚本的逐字替换；从已有 D 启动信息恢复内部 Token，不输出密钥。已做静态
Review、Python AST 与 Shell 语法检查，本地未编译、未执行服务切换或 GPU 测试。
当前状态见主表；后续对应 pull/push、其他并行模式及性能分别验收。

**通过证据（用户服务器回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T132131Z_pd_tp2_eager_prefix_reference_f947d7a0`。
- 录制目录：`test/distributed/results/20261127T132544Z_pd_generation_7cf4454a`。
- 15/15 正式完整服务基线用例 PASS，覆盖 Prompt 长度 1、128、511、512、513 的
  流式/非流式生成、仅首 Token、固定种子采样、并发 2/4 及三轮完整历史。
  录制退出码与编排总退出码均为 `0`。
- 两个 rank 均为 Eager Decode 增加 `140` 次、NCCL 调用增加 `3864` 次、
  前缀命中增加 `9` 次、复用增加 `3456` Token；Graph 捕获和回放增量均为 `0`。
  各 rank 的复用量分别记录，不重复累计同一逻辑 Token。
- 两个 rank 的 `passed=true`，基线完整性 `archive_complete=true`、
  P 保持不变 `p_unchanged=true`，综合 `passed=true`。
- 已保存后续对照文件：
  `test/distributed/results/20261127T132544Z_pd_generation_7cf4454a/reference.json`。

本次验收仅覆盖非 PD TP2 Eager+Prefix 基线与实际执行核查，不代表同配置 PD
生成 exact 通过。结果来自用户服务器，本地未代跑；服务器实际 Git 提交仍待从
本轮 `git_commit.txt` 补充。基线已用于同配置 TP2→TP2 pull（PD-V26）与
push（PD-V27），两种模式分别验收。当前状态见主表。

</details>

<a id="pd-v26"></a>

<details>
<summary>PD-V26｜第 7 步 TP2→TP2 pull / Eager+Prefix</summary>

**范围与部署**：P=[0,2]、D=[1,3]，两端均为普通 DP1×TP2，关闭 Graph 和
自定义 AllReduce，开启 Prefix，关闭 D→P 回传。通过现有 8000 pull Router
执行 15 个正式入口 exact 用例，对照 PD-V25 的
`test/distributed/results/20261127T132544Z_pd_generation_7cf4454a/reference.json`。

**切换边界**：核对 PD-V25 成功证据、基线完整性、当前完整服务和 P 的配置及
启动身份、GPU 映射和空闲状态后，只停止 8300 完整服务。等待其原生子进程退出，
将原启动参数中的角色、实例名、端口和日志路径改为 D，在 GPU 1、3 启动 8200；
保留其他配置。P 和 Router 不重启；不依赖 `pidfd_open`，不强杀进程。

**通过标准**：15/15 正式生成用例 exact PASS，生成及编排退出码均为 0，保留
Markdown/CSV/JSON/XLSX 报告。P/D 配置及启动身份在测试期间不变；两端各 rank
的 NCCL 调用有正增量，Graph 捕获及回放增量均为 0，D 各 rank 的 Eager Decode
有正增量。P 前缀复用须有各 rank 原生复用增量或本轮新请求 `local_reused`
证据，不重复累计 TP rank 的同一逻辑 Token；D 接收远端 KV，不要求 D 原生前缀
命中增加。D 端本轮拉取的完成批次和字节数须有正增量。

**实现边界**：Python 仅编排服务切换、调用已有正式生成测试及收集运行证据；
推理、调度、缓存和传输继续使用 C++/CUDA。完整独立命令从现有服务恢复内部
Token，不输出密钥；后台执行并保存完整命令、PID、日志、快照和退出码。
已完成静态 Review、Python AST 和 Shell 语法检查，本地未编译、未代跑。
本项不覆盖同配置 push、D→P 回传、其他并行模式、压力、故障或性能；当前状态见主表。

**通过证据（用户服务器回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T133704Z_pd_tp2_eager_prefix_pull_bf362f21`。
- 生成目录：`test/distributed/results/20261127T134159Z_pd_generation_a7210d1b`。
- 15/15 正式入口用例 exact PASS，覆盖 Prompt 长度 1、128、511、512、513 的
  流式/非流式生成、仅首 Token、固定种子采样、并发 2/4 及三轮完整历史。
  生成退出码与编排总退出码均为 `0`，`generation_passed=true`。
- P 两个 rank 均为 NCCL 增加 `504` 次、前缀命中增加 `2` 次、原生复用增加
  `512` Token；Eager Decode、Graph 捕获和回放增量均为 `0`，符合只执行
  Prefill 的职责。服务级本轮新请求 `local_reused=1664`，与各 rank 原生统计
  分别记录，不重复累计同一逻辑 Token。
- D 两个 rank 均为 Eager Decode 增加 `161` 次、NCCL 增加 `3864` 次，Graph
  捕获和回放增量均为 `0`；前缀命中、原生复用及本轮请求 `local_reused` 均为 `0`。
  D 接收远端 KV，符合约定，不要求本地前缀命中增加。
- 实际拉取取 D 端本轮增量（`side="d"`）：完成 `1008` 个传输批次、
  `1290338304` 字节；P、D、transfer 及综合 `passed` 均为 `true`。

本次仅验收上述四卡部署的 TP2 pull / Eager+Prefix 组合，多轮请求提供完整历史，
不代表 D→P 回传或性能通过。依据为用户服务器回传，本地未代跑；服务器实际
Git 提交仍待从本轮 `git_commit.txt` 补充。同配置 push 单独验收见 PD-V27。
当前状态见主表。

</details>

<a id="pd-v27"></a>

<details>
<summary>PD-V27｜第 7 步 TP2→TP2 push / Eager+Prefix</summary>

**范围与部署**：沿用 PD-V26 的 P=[0,2]、D=[1,3]，两端为普通 DP1×TP2，
Graph 和自定义 AllReduce 关闭，Prefix 开启，D→P 回传关闭。通过现有 8002
push Router 执行 15 个正式入口 exact 用例，继续使用 PD-V25 离线基线
`test/distributed/results/20261127T132544Z_pd_generation_7cf4454a/reference.json`
及相同 Prompt ID，不重新录制基线、不重启模型服务。

**执行前核对**：PD-V26 已通过；当前 P/D 配置、启动身份、GPU/rank 映射与该次
记录一致，Router 明确配置 push 且关闭回传。模型服务和现有 Router 没有在途请求，
离线基线的完成标识、21 条请求、15 个用例及报告摘要完整有效。

**通过标准**：15/15 用例 exact PASS，生成与编排退出码为 0，保留
Markdown/CSV/JSON/XLSX 报告。测试期间 P/D 配置与启动身份不变；两端各 rank
的 NCCL 增量为正，D 各 rank 的 Eager Decode 增量为正，所有 rank 的 Graph
捕获/回放增量为 0。P 前缀复用有各 rank 原生复用增量或本轮新请求
`local_reused` 证据；D 接收远端 KV，不要求其本地前缀命中增加。
push 的实际完成批次与传输字节数取 **P 端本轮正增量**。

**实现边界**：Python 仅负责前置核对、调用已有正式测试入口及汇总证据；推理、
调度、缓存和传输继续使用 C++/CUDA。完整独立命令从现有 Router 恢复内部
Token，不输出密钥；后台执行，保存命令、PID、日志、配置快照与退出码。
已完成静态 Review、Python AST 和 Shell 语法检查，本地未编译、未代跑。
本项不覆盖其他并行模式、D→P 回传、压力、故障或性能；当前状态见主表。

**通过证据（用户服务器回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T135547Z_pd_tp2_eager_prefix_push_719489b7`。
- 生成目录：`test/distributed/results/20261127T135547Z_pd_generation_aee05aa0`。
- 15/15 正式入口用例 exact PASS，覆盖 Prompt 长度 1、128、511、512、513 的
  流式/非流式生成、仅首 Token、固定种子采样、并发 2/4 及三轮完整历史。
  生成退出码与编排总退出码均为 `0`，`generation_passed=true`。
- P 两个 rank 均为 NCCL 增加 `504` 次、前缀命中增加 `2` 次、原生复用增加
  `768` Token；Eager Decode、Graph 捕获和回放增量均为 `0`，符合只执行
  Prefill 的职责。服务级本轮新请求 `local_reused=3584`，与各 rank 原生统计
  分别记录，不重复累计同一逻辑 Token。
- D 两个 rank 均为 Eager Decode 增加 `161` 次、NCCL 增加 `3864` 次；Graph
  捕获和回放增量均为 `0`，前缀命中、原生复用及本轮请求 `local_reused` 均为 `0`。
  D 接收远端 KV，符合本项约定，不要求本地前缀命中增加。
- 实际推送取 P 端本轮增量（`side="p"`）：完成 `1008` 个传输批次、
  `1290338304` 字节；P、D、transfer 及综合 `passed` 均为 `true`。

本次仅验收上述四卡部署的 TP2 push / Eager+Prefix 组合；多轮请求携带完整历史，
不代表 D→P 回传或性能通过。依据为用户服务器回传，本地未代跑；服务器实际
Git 提交仍待从本轮 `git_commit.txt` 补充。至此当前 TP2→TP2 部署的 D Graph
开关 × 双端 Prefix 开关 × pull/push 八种配置均已分别通过；P 保持 Eager。
普通 DP、异构 TP、Attention DP/EP 及其他范围继续单独验收，当前状态见主表。

</details>

<a id="pd-v28"></a>

<details>
<summary>PD-V28｜第 7 步准备：普通 DP2×TP1 离线基线</summary>

**约定范围（2026-11-27）**：由 TP2 组合转入普通 DP 验证。先在物理 GPU 1、3
部署一个完整服务，内部包含两个独立 TP1 副本（DP2×TP1），采用正式 `load`
调度，关闭 Graph、Prefix、自定义 AllReduce 和 D→P 回传。模型、Prompt ID、
采样、EOS、KV 页大小与容量沿用既有约定，经完整服务 Router 录制 15 个用例、
21 条请求与响应。已有 DP1×TP2 基线不能直接作为 DP2×TP1 的配置匹配对照。

**切换边界**：在服务器确认无在途请求后，停止占用 GPU 1、3 的现有 D，等待其
原生子进程退出，再启动完整 DP2 服务；当前 P 和 Router 保留。独立命令核对 PD-V27
成功记录、当前配置与启动身份、进程树和空闲状态；从 D 恢复内部 Token，不输出密钥。
新服务仅暴露 GPU 1、3 的 UUID，服务内逻辑设备为 0、1，分别供两个 TP1 副本使用。
命令后台运行，保存 PID、完整命令、日志、退出码和前后快照；不依赖 `pidfd_open`，
不强杀进程，不修改历史脚本。录制结束后保留完整服务，后续切回 PD 另行执行。

**通过标准**：15 个录制用例全部 PASS、退出码为 0，保存完整基线及
Markdown/CSV/JSON/XLSX 报告；实际配置为两个各含一个 rank 的独立副本，两个
副本的本轮 Eager Decode 均有正增量，Graph 捕获/回放均不增加。保存并发请求及
分发证据，确认两个副本实际工作；测试期间服务配置和启动身份不变。录制完成
标识、21 条记录和报告摘要须有效。本项只验收基线及副本执行，不代表 PD exact
或所有负载策略行为通过。

**后续 PD 边界**：该服务器只支持 GPU 0↔1、2↔3 的跨卡 P2P。基线验收时的旧路径中，Router 分别
选择 P/D 服务，各服务内部再独立选择副本；不能依靠两边相同的副本顺序或负载
策略保证每次都配到可通信 GPU。普通 DP 的 PD 生成验收须先核对候选与实际
配对路径，不能通过测试专用固定副本、跳过 P2P 检查或串行化并发来宣称正式 DP
调度通过。后续配对修复及其验收安排见 PD-V29/PD-V30。不可覆盖的组合继续保留待验；CPU 中转仍属后续功能。

**实现边界**：复用现有 C++ 调度与 CUDA 推理，Python 仅用于服务切换编排、正式
测试入口调用和证据保存。已完成命令 Review、Python AST 及 Shell 语法检查，
未本地编译、未执行服务切换或 GPU 测试；当前状态见主表。

**通过证据（用户服务器回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T141200Z_pd_dp2_reference_b341c743`。
- 生成目录：`test/distributed/results/20261127T141843Z_pd_generation_c92b3f35`。
- 15/15 正式完整服务录制用例 PASS；覆盖 Prompt 长度 1、128、511、512、513
  的流式/非流式生成、仅首 Token、固定种子采样、并发 2/4 和三轮完整历史。
  生成退出码与编排总退出码均为 `0`。
- DP 副本 0 位于物理 GPU 1，副本 1 位于物理 GPU 3；两个副本的本轮
  Eager Decode 均增加 `70` 次，Graph 捕获与回放增量均为 `0`，各自 `passed=true`。
  本次证据确认两个副本均实际执行，不把 Decode 次数当作请求数或负载评分。
- `archive_complete=true`、`p_unchanged=true`、综合 `passed=true`；基线文件为
  `test/distributed/results/20261127T141843Z_pd_generation_c92b3f35/reference.json`。

本项依据用户回传记录验收，本地未代跑。范围仅为上述非 PD 基线及双副本执行，
不代表普通 DP 的 P→D exact、负载策略全量行为、回传或性能通过；服务器实际
Git 提交仍待从本轮 `git_commit.txt` 补充。后续 PD 组合继续遵守上述 P2P 边界。

</details>

<a id="pd-v29"></a>

<details>
<summary>PD-V29｜第 7 步普通 DP2×TP1→DP2×TP1 pull：范围与服务器证据</summary>

**约定范围**：P 的两个独立 TP1 副本位于 GPU 0、2，D 的两个独立 TP1
副本位于 GPU 1、3；服务内部使用 `load`，Graph/Prefix/回传关闭。使用
PD-V28 的普通 DP2 基线，验证正式入口的 15 个生成用例，包括并发 2/4；输出
Token ID exact 一致，并分别记录各副本实际执行和 KV 传输证据。

**修复前发现（2026-11-27）**：旧路径由 P/D 分别选择本地副本，直到提交传输才检查
P2P。相同 `load` 配置和游标不能保证并发时总能配成 0→1、2→3；0→3、2→1 不可达。
该结论来自静态核对，没有启动失败的 GPU 用例；不记为服务器 FAIL。

**本轮实现**：Router 选服务后，由 P 查询 D 拓扑、筛选可达 P 候选并选定 P 副本；
D 在与该 P 可达的候选中选择 D 副本。双方按请求/交接身份保留同一配对，再执行
原有 Prefill/接收流程。预留计入待处理负载，不提前申请 KV；没有可行组合明确拒绝。
按实际 head 映射检查需要的边，支持 TP 对应边而不要求全互通。准备与传输再次核对
已绑定布局、GPU UUID 和 head 范围；取消、过期和重复交接不得改变或恢复已失效配对。

核心实现为 C++，拓扑查询使用 CUDA Runtime；Python 仅承载 HTTP、数据对象和测试。
模块职责见 [原生迁移说明](../docs/pd_disaggregation/NATIVE_MIGRATION.md)，验证顺序见
[测试说明](../docs/pd_disaggregation/TESTING.md#普通-dp-配对修复后的回归顺序)。
CPU 中转、跨服务拓扑搜索和历史 KV 回传的额外可达性不由本项覆盖。

本轮已 Review 并静态检查，未本地编译或切换服务器服务。用户已回传新核心构建成功；
前置配对控制测试补齐输入后复验 35/35 PASS、退出码 0，失败及复验记录见 PD-V30。
随后用户回传 protocol 41/41、Router 20/20 回归通过，两项退出码均为 0，证据分别
归入 PD-V02/PD-V03。前置控制回归与下述正式模型部署、生成分别记录。
PD-V28 的原版本验收成功保留；不能用配对控制测试替代正式 DP 并发生成验收。

**通过证据（用户服务器回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T152421Z_pd_dp2_pull_40c17100`。
- 生成目录：`test/distributed/results/20261127T153031Z_pd_generation_11cadb36`。
- 使用 PD-V28 的 `20261127T141843Z_pd_generation_c92b3f35/reference.json`；
  15/15 正式入口生成用例 exact PASS，覆盖 Prompt 长度 1、128、511、512、513
  的流式/非流式、仅首 Token、固定种子采样、并发 2/4 及三轮完整历史。
  生成退出码与编排总退出码均为 `0`，`stderr.log` 为空。
- 21 个实际请求中，P 两个副本的 `requests_by_replica=[11,10]`，D 同为 `[11,10]`；
  D 两个副本的 Eager Decode 增量为 `[81,80]`，确认双副本均实际执行。
  Decode 次数与请求数分开记录，不把上述分布推断为所有负载条件下的调度行为。
- D 本轮 `completed_batches=504`、`copied_bytes=1290338304`；`dp2_pull_runtime`
  为 PASS，`runtime_check.json` 中 `passed=true`。
- 本轮运行核查读取两端交接记录，检查请求/交接身份与 `pair` 一致、GPU UUID 对应
  P=[0,2] / D=[1,3]、配对只走 0→1 和 2→3；同时检查请求无错误、已解除占用及
  D 接收完成。上述核查通过，不以 HTTP 返回成功替代实际配对与传输证据。

本项依据用户回传记录验收，本地未编译、未代跑。本轮多轮用例提供完整历史，
不代表 D→P 回传验收；push、其他 Graph/Prefix 配置、负载策略全量语义、压力、
故障及性能分别保留待验。服务器实际 Git 提交尚未从本轮元数据取得，不推测提交号。
本组合的当前状态见主表，同配置 push 另列 PD-V31。

</details>

<a id="pd-v30"></a>

<details>
<summary>PD-V30｜第 2 步补充：35 个副本配对控制用例</summary>

**约定范围**：独立 `pairing` 测试注入 GPU 拓扑和控制 RPC，实际调用正式 C++ 的
Service/NativeReplica 选择与绑定逻辑。覆盖 pull/push、三种内部策略、长 Prompt、
并发预留、TP 对应边/拆分/合并/复制 head、UUID 重映射、模型不兼容、错误 manifest、
重复/变更交接、旧启动身份、取消/过期以及未配对 DP 的拒绝。

**通过标准**：35 个 case 全部 PASS、退出码 0；可达候选中的负载选择与配对一致，
预留不分配 KV，不可达/错误交接不提交拷贝，不改变已有配对；取消后不重新进入计算。
输出 Markdown、CSV、JSON、XLSX，记录启动信息与独立运行目录。

**首次服务器结果（用户回传，2026-11-27）**：新 `fastllm_pd_core` 构建成功；运行目录
`test/distributed/results/20261127T145511Z_pd_pairing_e91ac459`，退出码 1，35/35 FAIL，
均为 `KeyError: 'top_k'`。共用测试请求只传了 Token ID、输出长度和 EOS，遗漏正式请求
校验要求的 `top_k`、`seed`、`temperature`、`top_p`，各 case 在进入配对检查前失败。

**首次失败后的修复**：在共用请求构造中补齐 `temperature=0.0`、`top_k=0`、`top_p=1.0`、
`seed=20261126`，保留正式服务校验；仍为 35 个 case。本次仅修改 Python 测试输入，
无需重新编译 C++。已完成 Review、语法及请求字段静态核对；未本地编译或复跑原生测试。
首次失败证据保留，复验使用独立新目录；输入修复本身不作为测试 PASS 依据。

**服务器复验结果（用户回传，2026-11-27）**：运行目录
`test/distributed/results/20261127T150628Z_pd_pairing_f8f1c50b`，35/35 PASS，退出码 0，
用户展示的 `stderr.log` 为空。pull/push、三种副本策略、长 Prompt、分片拓扑及拒绝、
并发预留、重复/变更交接、取消/过期及准备竞争均通过。并发用例记录 concurrency=4、
requests=8、allocations=0；预留用例记录 reservations=4、prefill_calls=0。
本项依据用户服务器结果验收，本地未代跑；实际 Git 提交及原生扩展摘要待从该次
`summary.json` 的 metadata 补充，不以本地 HEAD 代替服务器版本。

该脚本不包含实际 CUDA 拷贝、模型计算或跨进程集成；已有协议/Router 回归证据分别见
PD-V02/PD-V03，真实模型组合仍由 PD-V29 验证。当前状态见主表。

</details>

<a id="pd-v31"></a>

<details>
<summary>PD-V31｜第 7 步普通 DP2×TP1→DP2×TP1 push：范围与服务器证据</summary>

**约定范围**：复用 PD-V29 的 P=[0,2]、D=[1,3]，双方普通 DP2×TP1、内部 `load`，
Graph/Prefix/回传关闭；push Router 须加载包含配对功能的当前核心。
使用 PD-V28 的离线基线执行同一组 15 个正式入口生成用例。

**通过标准**：15/15 Token ID exact PASS；两端请求/交接身份及 `pair` 一致，只走
实际可达 GPU 对；两个副本均实际承接请求，D 有实际 Decode；推送统计取 P 端本轮
`completed_batches`、`copied_bytes` 增量，不能沿用 pull 的 D 端统计。运行期间配置
与启动身份保持一致，结束后请求占用解除，生成和核查总退出码均为 0。

继续使用正式 C++ 配对/调度、CUDA IPC 与 Python HTTP 接口；编排和证据核查为
Python 测试职责。后台运行并新建独立结果目录，不覆盖 PD-V29 的服务器证据。
本项不覆盖回传、其余执行配置、故障或性能；当前状态见主表。

**首次服务器结果（用户回传，2026-11-27）**：编排目录
`test/distributed/results/20261127T155143Z_pd_dp2_push_6a10b0b6`；生成目录
`test/distributed/results/20261127T155148Z_pd_generation_783705e6`。
15/15 正式入口生成用例 exact PASS、生成退出码 0；覆盖约定的长度、流式/非流式、
仅首 Token、固定种子、并发与三轮完整历史。该生成范围已通过，不因后续核查失败
改写为生成失败。运行核查 `dp2_push_runtime` 返回 FAIL、总退出码 1，原因为
`RuntimeError: d 请求失败或尚未释放`；`runtime_check.json` 仅记录生成退出码，
当时尚无完整配对、双副本执行与传输增量的通过结论；后续复核见下文。

**脚本问题与复核安排**：提供给服务器的核查脚本把 `error`、`released` 和
`prefill_done` 合在一个断言中，并对 P、D 同时要求 `prefill_done=true`，报错不能
区分错误、未释放和 Prefill 标记。静态核对正式 C++ 路径：P 完成计算设置
`prefill_done`；pull 的 D 会轮询并同步该标记，push 的 D 则通过完成通知设置
`complete`（证据字段为 `completed`），不设置 `prefill_done`。
修正核查语义为：双方无错误且已释放；P 的 Prefill 完成；push 双方交接完成；
继续检查原定的两端身份/配对、实际 GPU、双副本执行与 P 端传输增量。
错误与缺失证据仍判 FAIL，不将其降级为 WARNING。

使用本次已保存的 `before.json`、`after.json`、GPU UUID、生成报告与原始报告，
在独立新目录后台复核；原始 FAIL 和快照保持不变，不重启服务、不重复发起模型生成。
本地仅进行代码 Review、脚本语法与文档差异检查，未编译或代跑服务器测试。

**服务器历史证据复核（用户回传，2026-11-27）**：独立目录
`test/distributed/results/20261127T155925Z_pd_dp2_push_recheck_3250c239`，
`dp2_push_saved_evidence` PASS、退出码 0、标准错误为空。
该次仅复核上述原运行的保存快照与生成报告，`evidence_only=true`；没有重新生成或
再次推送 KV。复核结果如下：

- P、D 两端各副本承接请求均为 [10,11]；两端请求/交接身份、配对和实际 GPU 对应一致。
- P 的 21 次交接全部 `prefill_done=true`、`completed=true`、`released=true`。
- D 的 21 次交接全部 `completed=true`、`released=true`，无请求错误；
  `prefill_done=true` 的数量为 0，与 push 完成通知路径一致，证实原核查断言不适用。
- D 的两个副本 Eager Decode 增量为 [80,81]。
- P 端本轮推送增量为 504 批、1290338304 字节；两端配置与启动身份未变，收尾状态正常。

结合原运行的 15/15 exact PASS，本项约定范围具备完整通过证据；当前状态见主表。
原运行退出码 1 和 FAIL 报告保持原样，与复核退出码 0 分别记录，不将复核伪装成重新运行模型。
本项不覆盖 Graph/Prefix 开启、回传、故障或性能。

</details>

<a id="pd-v32"></a>

<details>
<summary>PD-V32｜第 7 步准备：普通 DP2×TP1 Graph 基线</summary>

**约定范围（2026-11-27）**：接续 PD-V31，模型与固定 Prompt ID 沿用 PD-V28，
在物理 GPU 1、3 上部署完整服务，内部两个独立 TP1 副本、`load` 调度，开启
Decode CUDA Graph，关闭 Prefix、自定义 AllReduce 和 D→P 回传。复用现有
8001 完整服务 Router，通过正式生成入口录制 15 个用例、21 条请求与响应。
本项仅为非 PD 基线和实际 Graph 验证，不代表同配置 PD exact 通过。

**服务切换**：确认 P/D 空闲、配置与现有基线相符，核对端口监听进程和启动身份，
从当前服务环境恢复认证而不输出密钥；仅停止 8200 D，等待其原生子进程退出，
再用同一对物理 GPU 启动 8300 完整服务。P 和已有 Router 保留；P 仍是 Eager。
新服务仅暴露 GPU 1、3 的 UUID，内部设备为 0、1。保留原启动参数，只调整角色、
端口、日志目录和 Graph；不修改第三方代码，不依赖 `pidfd_open`，不强杀。

**通过标准**：15/15 录制用例 PASS、生成和编排核查退出码均为 0；基线完整标记、
21 条记录、配置和报告摘要有效，保存 Markdown/CSV/JSON/XLSX。两个副本各自
Graph 捕获与回放均有正增量，Prefix 保持关闭；原始前后快照、启动命令、GPU
分配及 PID 记录齐全。测试期间完整服务的配置与启动身份不变、请求无错误且
收尾释放；P 的服务与原生 worker 身份保持不变且无在途请求。不能只凭配置开关
认定 Graph 已实际执行，也不以基线录制替代 PD 对照。

**实现边界**：复用 C++ 调度、CUDA Graph 模型执行和 Python 服务薄接口；本次
Python 脚本仅负责服务切换、调用正式录制入口与核查保存的证据。命令后台运行，
新建独立结果目录，失败返回非零并保留已生成证据；结束后保留完整服务供检查，
不在本步骤自动切回 D。本地仅 Review、Python AST/Shell 语法及文档差异检查，
未编译、未启动服务或测试；当前状态见主表。

**服务器结果（用户回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T160834Z_pd_dp2_graph_reference_005febc3`。
- 录制目录：`test/distributed/results/20261127T161347Z_pd_generation_d9ceda41`；
  后续对照文件为该目录下的 `reference.json`，路径已保存至编排目录的 `reference.path`。
- 15/15 正式完整服务录制用例 PASS，覆盖约定的 Prompt 长度、流式/非流式、
  首 Token、固定种子采样、并发 2/4 及三轮完整历史；录制退出码为 0。
- 两个副本分别新增 Graph 捕获 10 次、回放 70 次，逐副本 `passed=true`；
  `archive_complete=true`、`p_unchanged=true`，整体 `passed=true`。
- `dp2_graph_reference_runtime` PASS，总退出码为 0；用户展示的编排与完整服务
  标准错误日志均为空。

本项依据用户服务器回传结果验收，本地未编译或代跑。此次验证范围为非 PD 基线录制、
双副本 Graph 实际执行、基线完整性及 P 保持不变；没有进行 PD exact 对照或 D→P 回传。
服务器实际 Git 提交尚未从本轮元数据取得，不以本地 HEAD 代替。对应普通 DP2 的
P Eager / D Graph、Prefix 关闭的 PD 对照证据另列 PD-V33/V34，当前状态见主表。

</details>

<a id="pd-v33"></a>

<details>
<summary>PD-V33｜第 7 步普通 DP2 pull / D Graph：范围与服务器证据</summary>

**约定范围（2026-11-27）**：P=[0,2]、D=[1,3]，两端普通 DP2×TP1、内部 `load`；
P 保持 Eager，D 开启 Decode CUDA Graph，Prefix 与回传关闭。使用 PD-V32 的
`20261127T161347Z_pd_generation_d9ceda41/reference.json` 和相同 Prompt ID，通过
现有 8000 pull Router 执行 15 个正式入口 exact 用例。

**服务切换**：核对基线完整性、服务配置/空闲状态及进程启动身份；仅停止 8300 完整
服务并等待其原生子进程退出，在物理 GPU 1、3 启动 D。D 进程可见顺序为物理
[1,3,0,2]，前两卡用于两个模型副本，其余卡供直接访问 P 的 KV。P 和 Router 保留，
不依赖 `pidfd_open`、不强杀；认证从服务环境恢复，不写入日志。

**通过标准**：15/15 Token ID exact PASS，生成和总退出码均为 0；仅统计本轮
21 次交接，两端身份及 `pair` 一致，只走 0→1、2→3；两个副本均承接请求，双方无错误
且占用解除，P Prefill 完成、D 接收完成。D 两个副本的 Graph 捕获/回放均有正增量，
P 捕获/回放增量为 0；D 本轮拉取批数和字节数均增加。配置与服务/native worker 身份
保持不变，P 与 pull Router 未重启。不得沿用 push 的 P 端传输统计或将历史请求混入。

**实现与证据**：正式核心为 C++ 调度/交接与 CUDA IPC/Graph；Python 仅做服务切换、
调用正式生成脚本及证据核查。复制 PD-V32 编排脚本至新目录，仅导入其工具函数，不
执行旧测试或文本替换历史脚本。后台任务保存 PID、命令、日志、退出码、前后快照、
GPU 分配、基线与工具脚本摘要；正式生成与运行核查分别保存四格式报告。
本地已完成 Review、Python AST/Shell 语法及差异检查；未编译、未切换服务或运行测试。
本项不涵盖 push、前缀复用、D→P 回传、故障、压力或性能，当前状态见主表。

**服务器结果（用户回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T162513Z_pd_dp2_graph_pull_43247f61`。
- 生成目录：`test/distributed/results/20261127T162931Z_pd_generation_712d616a`。
  15/15 正式入口 Token ID exact PASS，生成退出码 0；覆盖约定的 Prompt 长度、
  流式/非流式、首 Token、固定种子、并发 2/4 和三轮完整历史。
- P/D 两端本轮请求分配均为 [11,10]；P 的 Graph 捕获/回放增量均为 [0,0]，
  D 的捕获增量为 [11,10]、回放增量为 [81,80]，两个 D 副本均实际执行 Graph。
- D 本轮实际拉取 504 批、1290338304 字节；`dp2_graph_pull_runtime` PASS，
  整体 `passed=true`、总退出码 0。约定的配对、双端身份一致性、21 次交接完成释放、
  配置与进程身份稳定等检查通过；用户展示的编排与 D 标准错误日志为空。

本项按用户服务器回传结果记录，本地未编译或代跑；服务器实际 Git 提交尚未从本轮
元数据取得，不以本地 HEAD 代替。多轮用例提供完整历史，不代表 D→P 回传复用通过。

</details>

<a id="pd-v34"></a>

<details>
<summary>PD-V34｜第 7 步普通 DP2 push / D Graph：范围与服务器证据</summary>

**约定范围（2026-11-27）**：接续 PD-V33，P=[0,2]、D=[1,3]，两端普通 DP2×TP1、
内部 `load`；P 保持 Eager，D 开启 Decode CUDA Graph，Prefix 与回传关闭。
复用现有模型服务及 8002 push Router，不重启或新增服务。仍使用 PD-V32 的
`20261127T161347Z_pd_generation_d9ceda41/reference.json` 与相同 Prompt ID。

**通过标准**：15/15 正式入口 Token ID exact PASS，生成和总退出码均为 0；只统计本轮
21 次交接，两端请求与配对一致，只走 0→1、2→3，两个副本均实际承接请求。
P/D 均无错误、交接完成且占用解除；只有 P 要求 Prefill 完成，不以 D 的
`prefill_done` 判断 push 成败。D 两个副本的 Graph 捕获/回放均有正增量，P 对应增量
均为 0；实际推送批数及字节数取 P 端本轮增量。服务、原生 worker 身份及配置稳定。

**实现与证据**：正式核心继续使用 C++ 调度/交接和 CUDA IPC/Graph；Python 仅恢复
认证、调用正式生成入口及核查证据。将 PD-V31 旧脚本复制到新目录，只导入工具函数，
不运行其服务重启或旧核查逻辑。认证不写日志；后台任务保存独立目录、PID、完整命令、
日志、退出码、基线摘要、GPU 分配与前后快照；生成和运行核查分别输出四格式报告。
本地已 Review、Python AST/Shell 语法及差异检查，未编译或运行测试。
本项不包含前缀复用、回传、故障、压力或性能，当前状态见主表。

**服务器结果（用户回传，2026-11-27）**：

- 编排目录：`test/distributed/results/20261127T164336Z_pd_dp2_graph_push_42e2c0a2`。
- 生成目录：`test/distributed/results/20261127T164337Z_pd_generation_06cd5ba8`。
  15/15 正式入口 Token ID exact PASS，生成退出码 0；覆盖约定的 Prompt 长度、
  流式/非流式、首 Token、固定种子、并发 2/4 和三轮完整历史。
- P/D 两端本轮请求分配均为 [10,11]；P 的 Graph 捕获/回放增量均为 [0,0]，
  D 的捕获增量为 [10,11]、回放增量为 [80,81]，两个 D 副本均实际执行 Graph。
- P 本轮实际推送 504 批、1290338304 字节；`dp2_graph_push_runtime` PASS，
  整体 `passed=true`、总退出码 0。约定的可达配对、双端身份一致性、21 次交接
  完成释放、配置与进程身份稳定等核查通过；用户展示的编排标准错误日志为空。

本项按用户服务器回传结果记录，本地未编译或代跑；服务器实际 Git 提交尚未从本轮
元数据取得，不以本地 HEAD 代替。多轮用例提供完整历史，不代表 D→P 回传复用通过。

</details>

<a id="pd-v35"></a>

<details>
<summary>PD-V35｜第 7 步准备：普通 DP2×TP1 Graph+Prefix 基线</summary>

**约定范围（2026-11-27）**：接续 PD-V34，录制完整服务的普通 DP2×TP1、内部 `load`、
Graph/Prefix 均开启、回传关闭的非 PD 离线基线。使用 PD-V32 的相同 Prompt ID 和模型，
从正式 8001 Router 调用 15 个录制用例，生成完整 21 条请求/响应归档。

**服务切换**：先核对 PD-V34 通过结果、PD-V32 基线摘要、现有服务配置及空闲状态。
仅向 8200 D 的已确认进程发送 SIGTERM，等待其原生子进程退出；物理 GPU 1、3
改为完整服务，进程仅可见这两卡，内部为两个 TP1 副本。继承现有参数，将角色、端口、
实例名及日志目录改为完整服务配置，并开启 `--prefix-cache true`；P 与三个 Router
保持运行。不强杀、不使用 `pidfd_open`，认证从进程环境恢复且不写日志。

**通过标准**：15/15 录制用例 PASS、录制及总退出码为 0；基线完整标记、21 条请求、
配置和报告摘要有效。两个副本各自 Graph 捕获、回放、前缀命中和复用 Token 均有正增量；
本轮请求无错误且占用解除，模型 worker 与服务配置/身份稳定，P 与 Router 未重启。
不以开关开启替代实际执行证据，不以录制 PASS 替代 PD exact 验收。

**实现与证据**：正式核心为 C++ 调度、CUDA Graph 和前缀缓存；Python 仅做服务切换、
调用正式录制入口与证据核查。复制 PD-V32 脚本到本次独立目录，仅导入工具函数，
不执行旧主流程或替换历史脚本。后台任务保存 PID、完整命令、标准输出/错误、退出码、
基线与工具脚本摘要、GPU 分配、前后快照，录制与运行核查分别输出 Markdown/CSV/JSON/XLSX。
本地仅 Review、Python AST/Shell 语法及文档差异检查，未编译、未切换服务或运行测试。
录制后保留完整服务供核查；下一项再切回 D 并验证对应 pull/push。当前状态见主表。

**验收来源（用户明确确认，2026-11-27）**：用户在执行本项命令后回复“已经全部pass”。
按此前约定范围，确认 15 个非 PD 录制用例及双副本 Graph/前缀复用、基线完整性、
P/Router 保持不变的运行核查通过，主表标记“验收成功”。本轮尚未回传详细运行目录、
报告和具体计数，不编造捕获、回放、缓存命中数或服务器 Git 提交；后续取本次成功运行
保存的 `reference.path` 定位归档，并按既定摘要与配置校验后用于 PD 对照。
本地未编译或代跑；本项不代表对应 PD exact、D→P 回传、压力或性能通过。

</details>

<a id="pd-v36"></a>

<details>
<summary>PD-V36｜第 7 步普通 DP2 pull / D Graph / 双端 Prefix：验收范围</summary>

**约定范围（2026-11-27）**：接续 PD-V35，P=[0,2]、D=[1,3]，两端普通 DP2×TP1、
内部 `load`；P Eager、D Graph，双端 Prefix 开启、回传关闭。通过现有 8000 pull Router
运行 15 个正式生成 exact 用例，对照已通过的 PD-V35 离线归档，共覆盖 21 条请求。

**服务切换**：先确认最新 PD-V35 流程成功、归档摘要/配置/完整性、当前完整服务启动身份
及全部服务空闲。重启旧 P 以启用 Prefix；停止 GPU 1、3 上的完整服务并切回 D。
仅向已核实监听 PID 发送 SIGTERM，等待原生子进程退出后加载新模型；不强杀、不使用
`pidfd_open`，三个 Router 保持运行。认证从当前服务环境恢复，不输出令牌。

**通过标准**：15/15 exact PASS，生成及总退出码为 0；两端双副本均有请求，配对只走
GPU 0↔1、2↔3，各请求身份及配对一致、无错误且占用解除。P Prefill 和 D 接收均完成；
P 不要求以 `completed` 表示拉取源释放。两个 P 副本分别有本轮请求 `local_reused`
或原生缓存复用 Token 正增量；记录原生命中及复用计数，不能只检查 Prefix 开关。
D 两副本 Graph 捕获/回放均有正增量，P 捕获/回放不增加。D 本地前缀命中不作为必要
条件，因为本轮接收 P 的 KV。D 实际拉取批次与字节均有正增量，测试期间模型 worker、
服务配置和启动身份稳定、三个 Router 未重启。

**实现与证据**：正式核心为 C++ 配对、调度和前缀复用，CUDA Graph/IPC 执行计算与传输；
Python 仅做服务切换、调用正式测试入口及证据核查。复制 PD-V32 编排脚本仅导入工具函数，
不执行旧测试、不改写历史结果。后台独立目录保存 PID、命令、日志、退出码、基线摘要、
GPU 分配、前后快照及运行核查；生成与运行核查分别输出 Markdown/CSV/JSON/XLSX。
本地仅静态 Review、Python AST/Shell 语法与差异检查，未编译、未切换服务器或代跑测试。
本项不覆盖 D→P 回传、其他并行模式、故障、压力或性能。当前状态见主表。

**验收来源（用户明确确认，2026-11-27）**：用户在执行本项命令后回复“全部pass”。
按已约定范围确认 15 个 exact 用例及双副本前缀复用、D Graph、配对、完成释放、实际
KV 拉取和 Router 保持不变核查通过，主表标记“验收成功”。本轮尚未回传详细运行目录、
报告和具体计数，不编造各副本请求数、复用 Token 数、捕获/回放次数、传输字节或服务器
Git 提交；结果来自用户确认，本地未编译、未代跑。此结论不扩大至同配置 push、
其他组合或第 7 步整体验收。下一项同配置 push 可复用现有 P、D 服务。

</details>

<a id="pd-v37"></a>

<details>
<summary>PD-V37｜第 7 步普通 DP2 push / D Graph / 双端 Prefix：验收范围</summary>

**约定范围（2026-11-27）**：接续 PD-V36，P=[0,2]、D=[1,3]，两端普通 DP2×TP1、
内部 `load`；P Eager、D Graph，双端 Prefix 开启、回传关闭。复用现有 P、D 和 8002
push Router，不重启模型或 Router。使用上一轮 pull 记录的 PD-V35 离线基线和相同
Prompt ID，运行 15 个正式生成 exact 用例，共覆盖 21 条请求。

**通过标准**：生成及总退出码为 0、15/15 exact PASS；P/D 双副本均有请求，配对只走
GPU 0↔1、2↔3，各请求交接身份和配对一致、无错误、完成且占用解除。P 必须 Prefill
完成；push 的 D 不要求 `prefill_done` 为真，使用接收完成证据。两个 P 副本分别有
本轮请求本地复用或原生缓存复用 Token 正增量；D 两副本 Graph 捕获/回放正增量，
P 捕获/回放不增加。记录 D 本地缓存计数，但不要求命中正增量。P 实际推送批次、
字节均有本轮正增量；测试期间配置、启动身份、原生 worker 和服务 PID 保持稳定。

**实现与证据**：正式核心为 C++ 配对、调度及前缀复用，CUDA Graph/IPC 执行计算与传输；
Python 仅做前置核对、调用正式生成入口与证据核查。认证从现有服务环境恢复，不写日志。
复制旧 push 编排脚本仅导入工具函数，不执行旧主流程、不修改历史脚本或结果。
后台独立目录记录 PID、命令、日志、退出码、基线/工具脚本摘要、GPU 分配、前后快照、
运行核查和 Markdown/CSV/JSON/XLSX 报告；失败保留原始证据并返回非零状态。
本地仅静态 Review、Python AST/Shell 语法及差异检查，未编译、未启动服务器测试。
本项不覆盖 D→P 回传、其他并行模式、压力、故障或性能。当前状态见主表。

**验收来源（用户明确确认，2026-11-27）**：用户在执行本项命令后回复“全部pass了”。
按已约定范围确认 15 个 exact 用例及双副本前缀复用、D Graph、配对、完成释放、P 端
实际 KV 推送和服务保持不变核查通过，主表标记“验收成功”。本轮尚未回传详细运行目录、
报告和具体计数，不补写各副本请求数、前缀复用量、Graph 次数、传输字节或服务器 Git 提交。
结果来自用户确认，本地未编译、未代跑；本项不代表普通 DP Eager/Prefix 组合、其他
并行模式或第 7 步整体验收。下一项先录制普通 DP2×TP1、Graph 关闭 / Prefix 开启的
非 PD 基线，再验证对应 pull/push。

</details>

<a id="pd-v38"></a>

<details>
<summary>PD-V38｜第 7 步普通 DP2 Eager/Prefix 非 PD 基线：验收范围</summary>

**约定范围（2026-11-27）**：接续 PD-V37，将 GPU 1、3 的 D 切换为完整服务，
普通 DP2×TP1、内部 `load`、Graph 关闭、Prefix 开启、回传关闭。GPU 0、2 的 P
和三个 Router 保持运行，复用 8001 对照入口。运行 15 个正式基线录制用例，保存
21 条请求及其实际输出，供后续同配置 PD pull/push exact 对照使用。

**通过标准**：15/15 录制 PASS、录制及总退出码为 0；两个完整服务副本分别有
Eager Decode、前缀命中及复用 Token 正增量，Graph 关闭且捕获/回放增量为 0。
基线包含完整请求、响应、配置及报告摘要；本轮请求无错误且占用解除，模型 worker、
配置与启动身份保持稳定，P 和 Router 未重启。完整服务不以 PD 交接的 `completed`
字段判断生成完成，以正式输出、报告及释放证据为准。

**实现与证据**：C++ 执行正式调度、缓存和生成控制，CUDA 执行 Eager 推理；Python
仅用于服务切换、调用录制入口及证据核查。只向已核实的 D 监听进程发送 SIGTERM，
等待原生子进程退出后加载完整服务，不使用 `pidfd_open`。认证从现有服务环境恢复，
不输出或保存令牌；旧脚本仅复制并导入工具函数，不执行旧主流程或修改历史结果。
后台独立目录保存 PID、命令、日志、退出码、前后快照及运行核查，生成与核查报告
分别输出 Markdown/CSV/JSON/XLSX。命令已完成静态 Review、Python AST/Shell 语法
和差异检查；本地未编译、未切换服务或代跑测试。本项是非 PD 基线录制，
不代表对应 PD exact 或第 7 步整体验收通过。当前状态见主表。

**验收来源（用户明确确认，2026-11-27）**：用户在执行本项命令后回复“全部pass”。
按已约定范围确认 15 个正式录制用例、双副本 Eager/前缀复用、Graph 关闭、基线
完整性及 P/Router 保持不变核查通过，主表标记“验收成功”。本轮尚未回传详细运行
目录、报告及具体计数，不补写各副本 Eager 次数、缓存命中/复用量或服务器 Git 提交。
结论来自用户确认，本地未编译、未代跑。本项仅为非 PD 基线验收；下一项用该基线
验证同配置普通 DP pull，再验 push，不扩大为对应 PD exact 或第 7 步整体验收通过。

</details>

<a id="pd-v39"></a>

<details>
<summary>PD-V39｜第 7 步普通 DP2 pull、Eager/Prefix：验收范围</summary>

**约定范围（2026-11-27）**：P、D 均为普通 DP2×TP1、内部 `load`、Graph 关闭、
Prefix 开启、回传关闭；P 使用物理 GPU 0、2，D 使用物理 GPU 1、3。仅将 PD-V38
的完整服务切换为 D，P 和三个 Router 保持运行，复用 8000 pull Router 和 PD-V38
离线基线，运行 15 个正式生成 exact 用例（21 条请求）。

**通过标准**：15/15 exact PASS，生成及总退出码为 0；两个 P/D 副本均承接请求，
P 各副本有本轮实际前缀复用证据，D 各副本有 Eager Decode 正增量；两端 Graph
均关闭，捕获/回放增量为 0。每次交接的请求和配对一致，只走 0→1、2→3 可达 GPU
组合；请求无错误、双方占用解除、D 接收完成，D 本轮 KV 拉取批次及字节数有正增量。
不要求 D 前缀命中增量为正，不把 P 的 `completed` 字段作为 pull 生成完成条件。
模型配置、worker 和启动身份在测试期间稳定，P 自切换前起及三个 Router 均未重启。

**实现与验证**：核心配对、调度、缓存及交接控制由 C++ 执行，CUDA 负责 Eager
推理和 IPC 搬运；Python 仅编排服务切换、调用正式测试入口并核查证据。认证从现有
服务恢复，不输出令牌；停止前核实完整服务监听 PID、启动时间及空闲状态，SIGTERM
后等待其原生子进程退出，不停止 P 或 Router。后台独立目录保存命令、PID、日志、
退出码、基线摘要、前后证据及运行核查；生成和核查报告均包含 Markdown/CSV/JSON/XLSX。
命令完成静态 Review、Python AST/Shell 语法检查；本地未编译或代跑。本项不覆盖
同配置 push、D→P 回传、其他并行模式及压力/故障/性能；当前状态见主表。


**验收来源（用户明确确认，2026-11-27）**：用户在执行本项命令后回复“全部pass”。
按已约定范围确认 15 个 exact 用例、双副本前缀复用、D Eager 执行、两端 Graph 关闭、
配对、完成释放、D 端实际 KV 拉取及 P/Router 保持不变核查通过，主表标记“验收成功”。
本轮尚未回传详细运行目录、报告及具体计数，不补写各副本请求数、前缀复用量、
Eager 次数、传输字节或服务器 Git 提交。结论来自用户确认，本地未编译、未代跑。
本项验收时，普通 DP2 基础八种配置已通过七种，计划下一项验证 Eager/Prefix push；
后续结果与当前剩余范围以主表为准。

</details>

<a id="pd-v40"></a>

<details>
<summary>PD-V40｜第 7 步普通 DP2 push、Eager/Prefix：验收范围</summary>

**约定范围（2026-11-27）**：接续 PD-V39，P、D 均为普通 DP2×TP1、内部 `load`、
Graph 关闭、Prefix 开启、回传关闭；P 使用物理 GPU 0、2，D 使用物理 GPU 1、3。
复用现有模型服务和 8002 push Router，不重启服务、不编译。通过最近一次通过的
PD-V39 记录定位 PD-V38 离线基线及相同 Prompt ID，运行 15 个正式生成 exact 用例
（21 条请求）；本组合为普通 DP2 基础八种配置的最后一项。

**通过标准**：生成及总退出码为 0、15/15 exact PASS；P/D 双副本均承接请求，
每次交接的请求与配对一致，仅走 GPU 0→1、2→3；双方请求无错误、交接完成且占用解除。
P 必须 Prefill 完成；push 的 D 不要求 `prefill_done` 为真，使用接收完成证据。
两个 P 副本分别有本轮本地复用或原生前缀复用 Token 正增量；两个 D 副本分别有
Eager Decode 正增量，两端 Graph 均关闭且捕获/回放增量为 0。记录 D 前缀计数，
不要求 D 命中正增量。实际 KV 推送取 **P 端**本轮批次、字节正增量；配置、启动身份、
原生 worker、P/D 与 push Router 进程身份保持稳定。

**实现与证据**：核心配对、调度、缓存及交接控制由 C++ 执行，CUDA 负责 Eager 推理
和 IPC 搬运；Python 仅核对前置配置、调用正式生成入口和汇总执行证据。认证从
现有服务环境恢复，不输出令牌；复制旧脚本仅导入工具函数，不执行旧主流程。
后台独立目录保存命令、PID、日志、退出码、基线与工具脚本摘要、前后快照及运行核查；
生成和核查报告均包含 Markdown/CSV/JSON/XLSX，不覆盖历史结果。命令经过静态
Review、Python AST/Shell 语法和差异检查；本地未编译、未代跑服务器测试。
本项不覆盖其他并行模式、D→P 回传、压力、故障或性能；当前状态见主表。

**验收来源（用户明确确认，2026-11-27）**：用户在执行本项命令后回复“全部pass”。
按已约定范围确认 15 个 exact 用例、双副本前缀复用、D Eager 执行、两端 Graph 关闭、
配对、完成释放、P 端实际 KV 推送及服务保持不变核查通过，主表标记“验收成功”。
本轮尚未回传详细运行目录、报告及具体计数，不补写各副本请求数、前缀复用量、
Eager 次数、传输字节或服务器 Git 提交。结论来自用户确认，本地未编译、未代跑。
本项完成了当前四卡部署下普通 DP2×TP1、load、P Eager、回传关闭的基础八种配置：
D Graph 开关 × 双端 Prefix 开关 × pull/push；其他并行模式及第 7 步整体仍按各自范围验收。

</details>

<a id="pd-e07"></a>

<details>
<summary>PD-E07｜2026-11-29 新服务器环境、任务与拓扑核查</summary>

用户已更换服务器，先后台采集主机/boot 身份、Git 版本与工作区状态、GPU 型号/UUID/
显存/计算能力、拓扑和 P2P 读写能力、驱动/Toolkit/编译器/Python/NCCL，以及进程、
监听端口、模型和历史归档是否存在。命令保留 PID、完整命令、日志、查询结果和退出码。
本项为环境信息采集，不发生成请求、不重启或停止服务、不更新代码、不编译。
采集成功不表示空闲、可部署或 CUDA IPC 已通过；缺项与查询失败如实保留，回传后确定卡位。
旧 UUID、PID 和部署快照不作为新机当前身份；历史结果目录随 Git 同步不会自动迁移。

**用户服务器回传（2026-11-29）**：目录
`test/distributed/results/20261129T012937Z_pd_new_server_check_ab1e80d9`，主机
`2a6281df198c`（C.63100518），boot 为 `0b84ffba-5e50-4c50-9a7e-bf67e9266858`。
各查询 `query_exit_code=0`，采集结束；本次粘贴未展示独立 `exit_code` 文件，不补写其值。
Git 为 master/`7c06b8542a22bcd864454a1aacf5f0195e3044ed`，仅结果目录未跟踪。

- 4×Tesla V100-SXM2-32GB，计算能力 7.0，各空闲 32495 MiB；未见 GPU 计算进程，
  8000/8001/8002/8100/8200/8300 均未监听，仅代表该次快照。
- GPU0/1/2 位于 NUMA0、互联 PHB、P2P 读写互相 OK；GPU3 位于 NUMA1、跨组 SYS，
  与其余卡 P2P 读写均 TNS；无 NVLink。旧 P=GPU3、D=GPU0/2 分配不能沿用。
  混合部署候选为 P=GPU0、D=GPU1/2、full=GPU3，须经实际 IPC 和模型运行再确认。
- GPU UUID 依次为 `GPU-d0c99089-b4a2-96e7-34c6-71e57ffec92f`、
  `GPU-922f6bd8-8701-aa6c-d8b5-494b0962c4a3`、
  `GPU-108b3618-6b1e-8655-4c4c-c12c1bcbb3b2`、
  `GPU-466c0fc2-f339-372c-7622-5dde2ac7bf0b`。
- 驱动 580.178.04，默认 nvcc 13.0.88，GCC 13.3，CMake 3.28.3，Python 3.12.16。
  CUDA 13 已移除 Volta 离线编译及库支持，见
  [NVIDIA CUDA 13.0 发布说明](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-toolkit-release-notes/index.html)。
  系统可见 CUDA 12 与 13 的 runtime/cuBLAS，尚未证明 CUDA 12 编译器与头文件完整。
- 系统已有 `/lib/x86_64-linux-gnu/libnccl.so` 及 `.so.2`，版本、CUDA 构建变体与 SM70
  支持仍待核对；Python 未安装 nvidia-nccl-cu12 不等于系统 NCCL 不存在。
- 当前 venv 缺 transformers、tokenizers、numpy、openpyxl。模型路径、旧 CMakeCache、
  V44 reference.json 和 V64/V65 历史目录均存在；存在性不代替完整性校验。

本项按环境采集范围验收成功，不代表新机可立即构建或 GPU IPC 已通过。下一条命令仅补查
CUDA 12 nvcc/架构清单、头文件、NCCL 包版本与依赖；不编译、不安装、不修改 Git 或服务。

</details>

<a id="pd-e08"></a>

<details>
<summary>PD-E08｜第 8 步启动准备：部署前只读核查</summary>

2026-11-29 第 8 步可行范围获用户授权后，先核对新机服务启动条件。范围为 10 项：
V71 已完成归档、GPU0/1/2 UUID 与任务/端口空闲、V66 四个原生产物各自摘要与动态库、
模型配置/权重分片存在性、本地 Tokenizer 运行、P=GPU0 普通 TP1 与 D=GPU1/2 普通 TP2
正式参数验证及设备规划。规划使用三张卡的 UUID 显式保持双方可见，不裁剪对端 GPU。
GPU3 不参加；模型文件检查不是逐张量校验，动态库检查不是模型加载/前向或 NCCL 验收。

Python 仅负责只读检查、后台编排和报告，设备分配复用正式入口的参数校验与规划函数；
Tokenizer 仅本地加载、离线编码固定 Prompt。Router 需要 transformers/Tokenizer，不能
以此前无需这些依赖的 IPC PASS 推断服务已可启动。缺项保留 FAIL 与非零退出码，再按
实际结果补齐；不下载/安装、不更新 Git、不启动/停止模型服务、不触发编译或 GPU 推理。
阶段锁、公共 PD 锁和已有阶段目录防重复，命令/PID/查询日志/退出码与四格式报告均归
本次独立结果目录。命令已做 Review、Python AST/Bash 语法检查，本地未编译或代跑。


**服务器回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T030659Z_pd_e08_step8_preflight_e0299134`，
总退出码 1，完成 10/10 检查，7 PASS/3 FAIL。已通过 V71 归档、GPU/端口空闲、PD 扩展与
worker 产物、模型分片存在性、P TP1 与 D TP2 设备规划；两项 generate 协调器动态依赖检查
和 Tokenizer 查询失败。Git 为 `7c06b8542a22bcd864454a1aacf5f0195e3044ed`，三张目标卡
各空闲 32495 MiB，仅代表当次快照。本轮没有运行生命周期用例，V66/V69～V71 既有通过保留。

**检查条件纠正**：原后台命令错误地要求四个产物的 ldd 输出都含 libcudart.so.12。
核对服务器提交对应的 CMake，与当前工作区一致：两个 generate 协调器只链接进程控制库，
CUDA 依赖要求应保留给 PD 扩展和 GPU worker；协调器不直接链接 CUDA 不是失败。
用户随后补贴本轮两份 ldd 原文：两个协调器只列标准动态库，全部解析，没有 `not found`；
这两项原 FAIL 来自代理命令的统一 CUDA Runtime 检查误判，不要求重新编译。Tokenizer
stderr 明确为 `ModuleNotFoundError: No module named 'transformers'`，这是实际依赖缺项。

下一步仍属第 8 步启动准备：命令在独立 `pd_e08_dependency_recheck` 目录复制原检查并
修正 CUDA 条件，继续保留真实缺库与 CUDA13 混入检查，PD 扩展和 worker 仍须 CUDA12。
先检查已有任务与 GPU/端口空闲，再下载固定版本 wheel（优先 aria2、SHA256 校验；未安装
aria2 时明确记录原因后使用 Python 下载），通过 pip `--no-index --only-binary` 从本地
补齐 Tokenizer 依赖。固定 transformers 4.57.6、huggingface-hub 0.36.2、tokenizers 0.22.2；
其他满足约束的已安装依赖由 pip 复用，记录安装前后清单及 wheel/安装清单。随后复核原
10 项并输出 Markdown/CSV/JSON/XLSX；历史脚本、报告与退出码保持原样。该命令已完成
依赖元数据及 CPython3.12 Linux wheel 适配检查、AST/Bash 语法检查与 Review；本地未
下载/安装依赖、未编译或代跑；以下为用户随后回传的服务器结果。该准备阶段不启动模型
服务、不更新 Git，不将本项当作生命周期或 TP2 NCCL 验收。

**服务器复核回传（2026-11-29）**：新目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T031952Z_pd_e08_dependency_recheck_a5973ea1`，
用户贴出总报告 PASS 与全部 10/10 PASS。产物依赖、Tokenizer 本地编码、GPU/端口空闲、
模型文件和 P TP1/D TP2 规划均通过；依赖安装清单为该目录的 `install.json`。Git 仍为
`7c06b8542a22bcd864454a1aacf5f0195e3044ed`，CUDA12.6/SM70，GPU0/1/2 UUID 不变。
按约定的部署前核查范围验收成功，来源为用户回传，并非代理执行；本次未单独贴出
`exit_code` 和 `stderr.log`，不推断已核查其内容。原 FAIL 历史保留，10 项无需重跑。
下一阶段进入第 8 步普通 TP1→TP2、Eager/Prefix/回传关闭的 pull/push 生命周期，各 7 项；
模型加载、TP2 组内通信及实际生命周期仍须在真实运行中验证。

</details>

<a id="pd-v72"></a>

<details>
<summary>PD-V72｜第 8 步普通 TP1→TP2 pull 生命周期</summary>

2026-11-29 PD-E08 用户回传 10/10 PASS 后，本组按以下约定在用户服务器执行；回传证据见下文。
P=GPU0 普通 TP1，D=GPU1/2 单副本 TP2；双方显式可见相同的 GPU0/1/2 UUID，
FP16、Eager、Prefix/回传关闭、页长 128、KV Token 预算 2048；使用 V66 原生产物。
GPU3 不参与，原第 7 步继续暂停。正式入口执行 7 项：old_boot、expired、announce_only、
source_ready、target_ready、transfer_ready、client_disconnect。分别验证拒绝、四阶段
取消、重复取消和首 Token 后断连；transfer_ready 是传输完成后取消，不代表在途精确取消。

共享编排先读取 E08 总退出码与 PASS 报告，核对已有任务、目标卡/端口空闲与原生摘要；
只提取 E08 的只读辅助函数，不重跑依赖安装和完整 10 项准备矩阵。新建独立
`pd_v72_v73_tp1_tp2_lifecycle` 结果目录，阶段锁/公共 PD 锁与目录检查防重；启动本轮
P/D 与 pull Router，正式服务身份、单副本 rank 数、分页布局和执行配置检查通过后，
调用现有生命周期入口。另保存运行前后快照并验证 worker/boot 不变、释放/健康、D 两个
rank 的实际 NCCL 增量、D 拉取增量及 P 未推送；原始请求和各 case 证据独立保留。

pull 7 项与运行核查均通过后才进入 V73；两方向分别保存 Markdown/CSV/JSON/XLSX、
命令、日志与退出码，共 14 项生命周期，编排另有 8 项门槛/汇总检查，均不超过 50 项。
任务结束以 pidfd 仅清理本轮后代进程并回收，记录计划停止的服务退出码；需要强制结束或
有残留时清理判 FAIL。Python 只负责服务入口、测试与编排；推理、KV、协议、调度和资源
管理复用 C++，GPU 计算/IPC 为 CUDA，TP2 组内通信为 NCCL。未修改功能源码或 `.sh`，
未更新 Git。命令已 Review、AST/Bash 语法检查，修正了复核阶段覆盖运行前快照的问题并
再次静态检查；本地未编译、未运行模型/测试。

**服务器回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T033329Z_pd_v72_v73_tp1_tp2_lifecycle_dc45e337`。
用户先贴出 1/8（仅 preflight PASS）的中间报告，标题 FAIL 是未完成报告的保守状态；
该快照无总退出码、无 pull/push 报告，不能据此确认任务已经失败或仍存活，未重复启动。
随后同一目录回传总报告 PASS、8/8 编排核查全部 PASS，pull 与 push 各 7/7 全部 PASS。
pull 的错误 boot、过期拒绝、四阶段取消、首 Token 后断连均通过；双 rank 通信、D 拉取、
服务身份与释放核查通过。本项按约定范围验收成功，来源为用户服务器回传。总退出码及
两个子组退出码文件本次未单独贴出，不声称代理读取过这些文件，也不编造计数增量。
Git 仍为 `7c06b8542a22bcd864454a1aacf5f0195e3044ed`，CUDA12.6/SM70；本组已完成，
下一组为反向 P=GPU1/2 普通 TP2、D=GPU0 普通 TP1 的同配置生命周期，各方向独立验收。

</details>

<a id="pd-v73"></a>

<details>
<summary>PD-V73｜第 8 步普通 TP1→TP2 push 生命周期</summary>

与 V72 同一次后台任务，复用其 P/D 服务并新增 8002 push Router；7 项生命周期范围、
GPU 配置、执行模式与报告要求相同。独立验证 P 推送增量、D 未拉取、D 双 rank 实际
NCCL 执行、服务身份不变与请求释放；不把 pull 通过代替 push 通过。只有 V72 的生命
周期与运行核查均通过才发送 push 测试请求；未执行、异常和非零退出均保留实际状态。
**服务器回传（2026-11-29）**：与 V72 同目录，用户贴出 push 7/7 全部 PASS；P 推送、
D 双 rank 通信、服务身份与释放核查通过，process_cleanup PASS，总报告 8/8 PASS。
本项按约定范围验收成功，来源为用户服务器回传。两组共 14 项生命周期通过，8 项是另行
统计的编排与运行核查，不能混作 8 项生命周期。本次未单独贴退出码文件；本轮进程清理
已由报告确认通过，后续新任务仍应实时检查空闲，避免重复启动。反向 TP2→TP1 与其余
配置、真实在途取消、超时及压力等保留待验；不扩大为第 8 步全量或第 7 步生成验收通过。

</details>

<a id="pd-v74"></a>

<details>
<summary>PD-V74｜第 8 步普通 TP2→TP1 pull 生命周期</summary>

2026-11-29 用户在 V72/V73 完整 PASS 后要求执行下一步。按既定顺序验证反向配置：
P=GPU1/2 单副本 TP2、D=GPU0 TP1，双方保持 GPU0/1/2 UUID 可见；GPU3 不参与。
仍为 V66 产物、CUDA12.6/SM70、FP16、Eager、Prefix/回传关闭、页长 128、KV 预算
2048 Token。范围为现有 7 项拒绝/四阶段取消/首 Token 后断连；不覆盖在途精确取消、
真实超时、数值准确性或性能，不恢复第 7 步。

命令只读核查 V72/V73 原目录总退出码、两个子组退出码、8/8 与各 7/7 PASS 及清理记录，
然后将该目录保存的 runner 复制到独立 `pd_v74_v75_tp2_tp1_lifecycle` 目录。逐项精确替换
卡位、配置证据、标题和运行断言，记录原/新脚本 SHA256；原报告和代码不变。阶段锁、
公共 PD 锁、已有目录与后台实时 GPU/端口检查防重；本轮先验证 P 双 rank 的 NCCL 增量、
D 单 rank 的 Eager Decode 增量、D 拉取/P 未推送、身份不变及释放，pull 通过后才进入 V75。

复用正式 C++ 协议/调度/KV/生命周期和 CUDA GPU 计算/IPC，TP2 组内通信为 NCCL；Python
仅负责服务入口、测试和后台编排。复用原 8 项编排及每方向 7 项报告、日志/PID/退出码、
四格式输出与 pidfd 清理；读取历史记录不会重跑旧组。完整命令已 Review、Python AST、
Bash 语法及反向配置/断言/前后快照静态检查；本地未编译、未运行模型或服务器任务，
功能源码、`.sh` 与 Git 均未更新。

**服务器回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T034621Z_pd_v74_v75_tp2_tp1_lifecycle_e708c52f`。
用户贴出总报告 PASS、8/8 编排与运行核查全部 PASS，pull 与 push 各 7/7 PASS、两个
子组退出码均为 0。pull 的拒绝、四阶段取消、首 Token 后断连、P 双 rank 实际 NCCL、
D 单 rank Eager、D 拉取/P 未推送、身份与释放核查通过。本项按约定范围验收成功，来源
为用户服务器回传；没有代理执行结果，不编造尚未贴出的 NCCL/Eager/传输增量数值。
总退出码文件本次未单独出现在总报告之前，不声称已直接读取；依据完整 PASS 报告记录
验收。Git 仍为 `7c06b8542a22bcd864454a1aacf5f0195e3044ed`、CUDA12.6/SM70，
P=[1,2]、D=[0]，配置不变；本组完成后续不重跑。

</details>

<a id="pd-v75"></a>

<details>
<summary>PD-V75｜第 8 步普通 TP2→TP1 push 生命周期</summary>

与 V74 同一次后台任务，复用同一 P/D，新增 push Router；同配置独立执行 7 项生命周期，
并验证 P 双 rank 实际 NCCL、D 单 rank 实际 Eager Decode、P 推送/D 未拉取、身份不变、
释放及本轮进程清理。V74 的生命周期与运行核查均通过才提交本组请求；失败/未执行保留
实际状态，不能以 pull 通过代替 push。

**服务器回传（2026-11-29）**：与 V74 同目录，push 7/7 PASS、子组退出码 0；
push_runtime 与 process_cleanup 均 PASS，总报告 8/8 PASS。P 推送、D 未拉取、
P 双 rank NCCL、D 单 rank Eager、服务身份与释放核查通过。本项按约定范围验收成功，
来源为用户服务器回传；本轮进程清理已通过，后续新任务仍需实时确认空闲。与 V72/V73
合计 TP1↔TP2、Eager/Prefix/回传关闭的四组合 28 项生命周期通过，不扩大为第 8 步
全部范围、第 7 步生成准确性或性能验收。下一组为普通 TP1→普通 DP2×TP1：需分别
保留双副本实际参与、取消/断连和独立释放的证据，不能将单副本通过扩大为 DP2 全部通过。

</details>

<a id="pd-v76"></a>

<details>
<summary>PD-V76｜第 8 步普通 TP1→DP2×TP1 pull 生命周期</summary>

2026-11-29 用户要求在 V74/V75 通过后继续。P=物理 GPU0 TP1，D=物理 GPU1/2
两个独立 TP1 副本，普通进程 DP2、load 路由；P 可见顺序 0/1/2，D 可见顺序 1/2/0，
保持三卡可见供正式 IPC 查询，GPU3 不参与。复用 V66 产物、CUDA12.6/SM70、FP16、
Eager、Prefix/回传关闭、页长 128、KV 预算 2048 Token。

本方向 11 项：old_boot、expired、announce_only 各一次；source_ready、target_ready、
transfer_ready、client_disconnect 各连续两次。实际配对证据须证明每个配对/断连场景
覆盖 D 副本 0/1，物理 UUID 与 head 范围一致；非目标副本的执行状态和页占用不变，
所有请求已释放、每个副本 KV 空闲页回到总页数。断连须收到实际首 Token，两个 D
副本均记录 Eager Decode 增量；另核查 D 拉取/P 未推送、身份与 worker 不变。
这是顺序执行的副本隔离检查，不代表并发取消、精确在途取消、真实超时或性能通过。

完整 inline 命令复用 V74/V75 保存的 runner，在新结果目录替换编排函数；执行前核查
上轮完整报告与退出码、清理记录、阶段/公共锁、已有目录、实时任务/GPU/端口。
只调用规划 API 生成设备计划，实际模型启动另行记录；不把 P/D serve 的
`--parallel-plan` 当成只读预览。Python 负责测试与编排，正式协议、调度、KV 和资源
管理仍用 C++，GPU 模型与 IPC 用 CUDA；没有修改功能源码或 `.sh`，不更新 Git。
两方向共 22 项生命周期，另有 8 项编排核查；复用四格式报告和 pidfd 清理。
命令交付时已 Review、Python AST 与 Bash 语法检查；本地未编译、未运行模型。

**服务器回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T041414Z_pd_v76_v77_tp1_dp2_lifecycle_fc7c250d`。
用户回传 pull 11/11 PASS、子组退出码 0，总编排报告 8/8 PASS。四个配对/断连场景的
两次执行均分别选择 D 副本 0、1；所有行的 unused_replicas_unchanged 与
all_pages_released 均为 True。两条断连请求均 retries=0，选中副本的 Eager Decode
分别 +3；该计数不表示客户端收到 3 个 Token。pull_runtime PASS，D 拉取、P 未推送、
身份与释放核查通过；未贴原始增量文件，不编造传输字节或批次数。本项按约定范围验收
成功，依据为用户服务器回传。Git 仍为 `7c06b8542a22bcd864454a1aacf5f0195e3044ed`，
CUDA12.6/SM70、P=[0]、D=[[1],[2]]、load、Eager/Prefix/回传关闭，配置与计划相符。

</details>

<a id="pd-v77"></a>

<details>
<summary>PD-V77｜第 8 步普通 TP1→DP2×TP1 push 生命周期</summary>

与 V76 同轮、同一 P/D 模型服务，V76 生命周期与运行核查通过后启动 8002 push Router。
独立执行同样 11 项，保存每个配对/断连场景的双副本覆盖、非目标副本不变及 KV 归还证据；
验证 P 推送/D 未拉取和两个 D 副本实际 Eager Decode，最后核查本轮进程正常清理。
任何用例失败保留原始证据并返回非零；没有最终退出码时不能把中途汇总当作最终结论。
本项不覆盖第 7 步生成准确性；V62/V63 仍暂停，不重判历史输出。

**服务器回传（2026-11-29）**：与 V76 同目录，push 11/11 PASS、子组退出码 0。
四个配对/断连场景均覆盖 D 副本 0/1；非目标副本不变、所有 KV 页归还，两条断连均
retries=0、选中副本 Eager Decode 各 +3。push_runtime 与 process_cleanup 均 PASS，
总报告 8/8 PASS；本项按约定范围验收成功，来源为用户回传。总退出码文件本次未单独
贴出，不声称代理读取过该文件。与 V76 共 22 项生命周期通过；累计本机 V72～V77
六组合共 50 项，分多轮独立执行，不是单脚本 50 项。后续建议验证反向普通 DP2×TP1→TP1
双源副本，仍属于第 8 步；本次未启动新测试。并发取消、在途取消、真实超时及其余配置
仍待验，不扩大为第 8 步全量通过。

</details>

<a id="pd-v78"></a>

<details>
<summary>PD-V78｜第 8 步普通 DP2×TP1→TP1 pull 生命周期</summary>

2026-11-29 用户在 V76/V77 通过后要求执行下一步。P=物理 GPU1/2 两个独立普通
TP1 副本，DP2、load 路由；D=物理 GPU0 单副本 TP1。P 可见顺序 1/2/0，D 为
0/1/2，GPU3 不参与；复用 V66 产物、CUDA12.6/SM70、FP16、Eager、Prefix/回传
关闭、页长 128、KV 预算 2048 Token。

pull 单独 11 项：old_boot、expired、announce_only 各一次；source_ready、
target_ready、transfer_ready、client_disconnect 各两次。四个配对/断连场景均须
实际覆盖 P 副本 0/1，核对双端相同 request/transfer/pair、GPU UUID 与完整 head
范围；source_ready、transfer_ready、client_disconnect 还须 P 的 prefill_done
为真，后两者须 D completed。断连收到实际首 Token 后关闭，D Eager Decode 增加，
无重试；每次取消/断连后未选中 P 副本状态与占用不变，所有副本 KV 页全部归还。
独立运行核查保持身份、配置和 worker 不变，并验证 D 拉取/P 未推送。

完整 inline 命令只读核查 V76/V77 总/子组退出码、8/8 与各 11/11 报告、coverage
及正常清理，校验归档 runner 摘要后复制到新的结果目录。按函数精确修改卡位、角色
与断言；阶段锁/公共锁、已有目录和后台实时 GPU/端口/任务检查防重。复用报告、
日志、PID、退出码、四格式输出和 pidfd 清理；没有新增 `.sh`、更新 Git 或重新编译。
Python 仅负责测试与编排，正式调度、协议、KV 和生命周期仍由 C++ 执行，GPU
计算与传输由 CUDA 执行。命令已 Review，Python AST、Bash 语法、生成脚本差异与
角色/配置/前后快照静态检查通过；以上为命令交付时记录，本地未编译、未运行 GPU。
本范围不代表并发取消、精确在途取消、真实超时、负载策略完整性能或第 7 步生成验收。

**服务器回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T043013Z_pd_v78_v79_dp2_tp1_lifecycle_2981aa6a`。
用户贴出 pull 11/11 PASS、子组退出码 0，总报告 8/8 PASS；四个配对/断连场景
均分别选择 P 副本 0、1，D 均为副本 0。source_ready、transfer_ready、
client_disconnect 共六项的 source_prefill_done 均为 True；target_ready 不要求
P 已计算，不能将其空值写成 Prefill 已通过。全部 11 项 unused_replicas_unchanged
和 all_pages_released 均为 True；两条断连均 retries=0、D Eager Decode 各 +3。
pull_runtime PASS，双端身份/配置/worker、D 拉取/P 未推送及释放核查通过，传输
原始计数未贴出，不编造批次或字节。本项按约定范围验收成功，依据为用户服务器回传。
Git 仍为 `7c06b8542a22bcd864454a1aacf5f0195e3044ed`，CUDA12.6/SM70，
P=[[1],[2]]、D=[0]、load、Eager/Prefix/回传关闭，配置与计划一致。

</details>

<a id="pd-v79"></a>

<details>
<summary>PD-V79｜第 8 步普通 DP2×TP1→TP1 push 生命周期</summary>

V78 生命周期与运行核查均通过后，复用同一 P/D 新增 8002 push Router，独立执行
同样 11 项双源副本用例，改核查 P 推送/D 未拉取；最后清理本轮进程并保留清理证据。
两方向共 22 项生命周期，另有 8 项编排/运行核查，共 30 项，未超过单脚本 50 项。
任一用例失败保留证据并返回非零；中途汇总不代替最终退出码。第 7 步仍暂停。

**服务器回传（2026-11-29）**：与 V78 同目录，push 11/11 PASS、子组退出码 0。
四个配对/断连场景均覆盖 P 副本 0/1；三个需计算场景各两次均 source_prefill_done=True，
未选中副本不变、所有 KV 页归还。两条断连均 retries=0、D Eager Decode 各 +3；
push_runtime、process_cleanup 均 PASS，总报告 8/8 PASS。本项按约定范围验收
成功，来源为用户回传；总退出码文件本次未单独贴出，不声称代理读取过该文件。
与 V78 共 22 项生命周期通过；V76～V79 普通 TP1↔DP2×TP1 共 44 项，加 V72～V75
普通 TP1↔TP2 共 28 项，本机八组合累计 72 项，分轮执行，不是单脚本用例数。
后续 Attention DP2/EP2→普通 TP1 已由用户回传 V80/V81 通过，仍属第 8 步，详见对应证据。
普通 DP 的未选中副本状态断言不能直接套用共享 EP 组，须按实际共享通信职责调整。
并发/在途取消、真实超时及其他配置保留待验；第 7 步不恢复。

</details>

<a id="pd-v80"></a>

<details>
<summary>PD-V80｜第 8 步 Attention DP2/EP2→普通 TP1 pull 生命周期</summary>

2026-11-29 用户在 V78/V79 通过后要求执行下一步。P=物理 GPU1/2，共享 EP2 组、
Attention DP2/TP1、load 路由；D=GPU0 普通 TP1。P 可见顺序 1/2/0，D 为 0/1/2；
复用 V66 四个产物，CUDA12.6/SM70、FP16、Eager、Prefix/回传关闭。P 使用 MoE
协调器和连续 KV，不传普通分页参数；D 使用 TP 协调器，分页 128、预算 2048 Token。

pull 单独 11 项：old_boot、expired、announce_only 各一次，source_ready、target_ready、
transfer_ready、client_disconnect 各两次。四个配对/断连阶段均须实际覆盖 P 副本 0/1，
双端 request/transfer/pair、UUID、head 范围及连续到分页布局一致；三个需计算阶段各
两次须 Prefill 完成，断连须实际收到首 Token、D Eager Decode 增长且无重试。

共享 EP 组的 Hold rank 仍参与专家计算/通信及持久 KV 预留，不能要求所有执行状态不变。
每项检查未选中 P 的私有请求状态和前缀缓存不变、P 活动请求字段归零、传输预算归还、
D 页全部归还、服务健康且控制消息排空。P 预算空闲不是连续 KV 逐元素或物理释放证明；
持久预留允许保留到停机，最终要求原生 shutdown 成功、两个 rank 的请求/持久 KV/
工作区/前缀设备字节归零。共享 EP 组身份及双源 Prefill 完成作为正式路径执行证据，
现有 AllReduce 计数不覆盖直接 EP 集合通信，不把该计数写成 EP 通信量。

命令先检查 V78/V79 总/子组退出码、8/8 与 11/11 报告、双副本覆盖、清理及 runner
摘要，然后复制并精确适配归档 runner。阶段锁、公共锁、已有目录与实时 GPU/端口/任务
检查防重复启动。后台记录 PID、完整命令、stdout/stderr、退出码、Markdown/CSV/JSON/XLSX，
只清理本轮创建的进程。没有 Git 更新、重新编译或新增 `.sh`；Python 仅用于测试与编排，
正式调度/协议/KV/生命周期为 C++，GPU 计算与传输为 CUDA。

命令已 Review，Python AST、Bash 语法、配置/证据字段和生成脚本差异静态检查通过；
以上为命令交付时记录，本地未编译、未运行 GPU。本范围不覆盖并发/传输在途取消、真实超时、
性能或第 7 步生成准确性。

**服务器回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T045142Z_pd_v80_v81_ep2_tp1_lifecycle_1d51cf6e`。
用户贴出 pull 11/11 PASS、子组退出码 0，总报告 8/8 PASS。四个配对/断连场景均
分别覆盖 P 副本 0、1，目标均为 D 副本 0；三个需计算场景共六项 Prefill 完成，
target_ready 不要求 P 计算，空值不作为 Prefill 证据。全部 11 项未选中请求状态不变、
请求释放、D 页归还和 P 传输预算空闲均 True；两条断连 retries=0、D Eager Decode
各 +3。pull_runtime PASS，包含共享 EP 组身份、双源 Prefill 完成和 D 拉取方向检查。
本项按约定范围验收成功，依据为用户服务器回传，不是代理本地运行。Git 仍为
`7c06b8542a22bcd864454a1aacf5f0195e3044ed`，CUDA12.6/SM70，配置与计划一致。
原始运行计数未贴出，不编造 NCCL 次数、传输批次或字节。

</details>

<a id="pd-v81"></a>

<details>
<summary>PD-V81｜第 8 步 Attention DP2/EP2→普通 TP1 push 生命周期</summary>

V80 生命周期与运行核查通过后，复用同一 P/D，在 8002 启动 push Router，独立执行
相同 11 项，要求 P 推送且 D 不拉取。最后核查原生 EP 正常卸载、全部本轮进程退出，
保存 shutdown 及清理证据；缺失或失败返回非零。与 V80 共 22 项生命周期，另有 8 项
编排/运行/清理检查，共 30 项，不超过单脚本 50 项。原 V78/V79 的验收成功与历史
证据保留，第 7 步继续暂停。

**服务器回传（2026-11-29）**：与 V80 同目录，push 11/11 PASS、子组退出码 0。
四个配对/断连场景均覆盖 P 副本 0/1，三个需计算阶段共六项 Prefill 完成；全部请求
释放、未选中请求状态不变、D 页归还、P 传输预算空闲。两条断连 retries=0，D Eager
Decode 各 +3。push_runtime、process_cleanup 均 PASS，总报告 8/8 PASS；按本轮
已交付命令，process_cleanup 包含原生 EP 正常卸载及两个 rank 的请求/持久 KV/工作区/
前缀设备字节归零检查。用户未单独贴出总退出码文件和 shutdown 原文，不声称代理读取过
这些文件；按完整 PASS 报告的约定范围验收成功，不追加门槛或重跑。
本机 V72～V81 十组合累计 94 项生命周期通过；本轮没有并发取消、在途取消或性能结论。
后续同拓扑 D CUDA Graph 的 V82/V83 已回传各 11/11 生命周期 PASS，D 正常卸载
首次失败已通过 E09 独立补验收尾；历史失败证据保留，V80/V81 结论不变。

</details>

<a id="pd-v82"></a>

<details>
<summary>PD-V82｜第 8 步 Attention DP2/EP2→普通 TP1、D Graph pull 生命周期</summary>

2026-11-29 用户在 V80/V81 通过后要求执行下一步。保持 P=物理 GPU1/2 Attention
DP2/EP2、Attention TP1、load、Eager、连续 KV；D=GPU0 普通 TP1，新增 CUDA Graph，
分页 128、预算 2048 Token。两端 Prefix/回传关闭，CUDA12.6/SM70、FP16，复用 V66
产物；GPU3 不参与。P 的分页参数限制和共享 EP 组检查沿用 V80，不传 D 的分页参数。

pull 单独 11 项，沿用 V80 的三项服务级检查及四个配对/断连阶段各两次；四个阶段须
覆盖 P 副本 0/1。三个需计算阶段的实际 Prefill、配对 UUID/head/layout、P 请求私有
状态隔离、D 页归还与 D 拉取方向检查保留。断连每次须实际收到首 Token、无重试，
D 捕获与 warmup 各增加 1、回放增加至少 1、Eager Decode 不增加；整组两条断连
累计捕获与 warmup 各 +2。其他控制场景不因没有 Decode 而强求 Graph 回放。

复用正式 Python Graph 证据校验函数检查配置、计数合法性及无回退；每项前后 D 必须
没有活动 Graph、Graph 工作区归零、活动/缓存页和前缀设备字节为零，分页预算全部归还。
P 保持 Eager，两个源副本各三个需计算场景完成 Prefill；共享 EP 通信不套用普通 DP
全部执行计数不变断言。生命周期通过不代表第 7 步生成准确性或第 8 步全量通过。

完整 inline 命令检查 V80/V81 总/子组退出码、8/8 与各 11/11 报告、coverage、清理、
EP 卸载记录和 runner 摘要后，在新目录精确适配副本参数与断言。继承阶段/公共锁、
已有目录防重、实时 GPU/端口/任务检查、后台日志/PID/命令/退出码、四格式报告和本轮
进程清理；不更新 Git、不编译、不新增 `.sh`。正式调度/协议/KV/生命周期为 C++，
GPU 计算/传输为 CUDA，Python 仅负责入口适配、测试和编排。

命令已 Review；Python AST、Bash 语法、生成脚本差异、配置与 Graph 状态/计数语义
静态核查通过。以上为命令交付时记录，本地未编译、未执行模型或 GPU 测试。
本范围不含并发/传输在途取消、真实超时、Graph 捕获进行中强制打断或性能验收。

**服务器回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T050530Z_pd_v82_v83_ep2_tp1_graph_lifecycle_f5cbd2b9`。
pull 11/11 PASS、子组退出码 0，pull_runtime PASS。四个配对/断连阶段分别覆盖
P 副本 0/1；需计算阶段 Prefill 完成，全部请求释放、D 页/Graph 释放和 P 传输预算
归还通过。两次断连各 captures +1、replays +3、warmups +1、eager_decodes +0、
retries=0。Graph 的实际执行与请求级释放已通过，不因后续停机记录缺失撤销这些结果。
总编排报告唯一失败为 process_cleanup：RuntimeError: 缺少唯一D正常卸载证据。
用户随后回传总退出码 1，原总 FAIL 保留，当时 D 正常卸载范围尚未验收。
后续 E09 同拓扑单请求正常停机补验已由用户回传 4/4 PASS，补齐共同收尾范围；
本项按原生命周期报告与独立补验组合验收成功，未重跑原 11 项，原报告不改写。

</details>

<a id="pd-v83"></a>

<details>
<summary>PD-V83｜第 8 步 Attention DP2/EP2→普通 TP1、D Graph push 生命周期</summary>

V82 生命周期和运行核查通过后复用同一 P/D，在 8002 启动 push Router，执行相同
11 项，验证 P 推送/D 不拉取。两条断连须各新增捕获且实际回放，取消后 Graph 和工作区
清理；模型继续驻留供后续请求使用。最后检查 P 原生 EP 正常卸载，并新增 D 原生
shutdown 检查：状态 PASS、shutdown_complete、Graph 执行模式、请求 KV 为空、
Graph 无活动/工作区、卸载后计数及 KV 资源归零，保存两端独立卸载证据。这里只要求
Graph/KV 等被记录的资源归零，不将仍存在于卸载快照的通信上下文工作区解释为泄漏。

V82/V83 共 22 项生命周期，另有 8 项编排/运行/清理检查，共 30 项，未超过 50 项；
任一失败保留证据并返回非零；V80/V81 已验收范围保留，不重复运行历史 Eager 组合，
第 7 步继续暂停。

**服务器回传（2026-11-29）**：与 V82 同目录，push 11/11 PASS、子组退出码 0，
push_runtime PASS。双源覆盖、实际 Prefill、请求释放、D 页/Graph 归还全部通过；
两条断连各捕获 +1、回放 +3、warmup +1、Eager Decode +0、retries=0。
总报告 8 项中 7 PASS，唯一 FAIL 为 process_cleanup 缺少唯一 D 正常卸载证据。
原运行已执行 22/22 生命周期通过，当时收尾独立未通过，不把它解释成 Graph 回放失败，
也不能仅凭缺少文件断言存在 GPU 资源泄漏。

**源码定位与服务器日志核对（2026-11-29）**：命令收尾向服务发送 SIGTERM；
`tools/fastllm_pytools/process_tp.py:344` 将其转换为 SystemExit。普通 TP 的
`tools/fastllm_pytools/qwen3_process_session.py:448` 在异常退出时直接走 _dispose，
不调用正常 close；正常 close 才在同文件第 443 行保存 shutdown.json。该机制与本轮
要求 D 正常卸载记录的收尾断言不匹配，命令交付时未识别这一差别。Attention EP
退出逻辑不同，P 正常卸载检查先于 D 检查；当前报错发生在后者，不能把 P 的结果
替代 D 卸载证据。

用户后续回传总退出码 1，P/D 服务退出码均 143；cleanup 记录 9 个 PID，forced=[]、
remaining=[]。D 原生目录只有 command、ready 及两个空日志，shutdown.json 数量为 0；
路径与原命令匹配，原生程序确实以 --cuda-graph 1 启动。外层 forced 为空只说明
测试收尾未追加强杀，不代表普通 TP 内部异常回收执行了正常卸载握手。
D HTTP 日志有四次 InterruptedError 后写回已断连接引发 BrokenPipe，与四条主动断连
场景一致；不能把这些日志改写为本轮 Graph 计算失败。日志异常处理另行待办。

正常停机机制已定位：仅改正式 PD Python 服务入口，在服务已确认排空且收到 SIGTERM
时，先正常退出模型上下文，再传播原 143；其他异常及未排空路径不改。改动与单请求
补验记录见 E09；不改历史报告、不重跑已通过 22 项，不修改 C++/CUDA 或全局会话类。
后续 E09 已由用户回传 4/4 PASS，共同 P/D 正常卸载与进程清理检查通过；本项按
原 push 生命周期/运行报告与独立共同收尾补验组合验收成功，未声称重新执行 push 整组。

</details>

<a id="pd-v84"></a>

<details>
<summary>PD-V84｜第 8 步普通 TP1→TP1、D Graph pull 生命周期</summary>

2026-11-29 E09 收尾后，用户要求继续下一步。P=物理 GPU1 普通 TP1 Eager、
D=物理 GPU0 普通 TP1 Graph，双端分页 KV（页长 128、预算 2048 Token）、FP16、
Prefix/回传关闭。P 可见顺序 1/2/0、D 为 0/1/2，实际模型仅用 GPU1/0；
GPU2 不部署模型，GPU3 不参加。复用 V66 产物、CUDA12.6/SM70 及已同步停机修正。

本方向 7 项：old_boot、expired、announce_only、source_ready、target_ready、
transfer_ready、client_disconnect；复用正式生命周期入口。四个配对/断连阶段核对
P/D 副本均 0、物理 UUID、完整 head 与分页 128 布局；需计算的三个阶段要求实际
P Prefill 完成。每项核对身份、请求/控制排空、KV 页归还；断连收到实际首 Token 后
要求 D 新增 Graph 捕获/warmup 各 1、实际回放且无 Eager 回退、Graph 工作区释放。
独立 runtime 检查本方向统计增量、P 三次 Prefill、D 拉取/P 未推送和服务身份保持。

完整 inline 命令核对 E09 总退出码、4/4 PASS、Graph 与正常卸载/清理记录，校验其
runner 固定摘要后复制并精确适配。保留已审查代码差异/修复摘要与 V66 产物核查；
后台实时检查 GPU/端口/任务，阶段锁和公共锁防重复。无需再次更新 Git、编译或改动
功能源码，不新增 .sh；只在新独立结果目录保存 runner、命令、PID、日志与报告。
Python 负责测试/编排，正式调度/协议/KV/资源管理由 C++ 执行，GPU 计算和 IPC 为 CUDA。
命令已 Review，外层/生成脚本 AST、Bash 语法、函数差异、卡位、计数与断言静态核查
通过；以上为命令交付时记录，本地未编译、未加载原生扩展或运行模型。

**服务器回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T060055Z_pd_v84_v85_tp1_tp1_graph_lifecycle_a224a00c`。
用户回传总报告 PASS、8/8 全部 PASS；pull 7/7 PASS、子组退出码 0。四个配对/断连
阶段均 P/D 副本 0，三个需计算阶段 source_prefill_done=true；全部请求、P/D 页与
D Graph 已释放，未使用状态不变。断连 retries=0、captures +1、replays +3、
warmups +1、eager_decodes +0，实际 Graph 和无回退检查通过。pull_runtime PASS，
按既定检查包含 D 拉取/P 未推送、P 三次 Prefill 和身份保持；未贴传输统计原文，
不编造传输批次或字节数。Git 为 `5a1a94c3c2bf6e7160226a7f61e6fd4559020161`、
CUDA12.6/SM70，配置及修复摘要与计划一致。本项按约定范围验收成功，来源为用户
服务器回传；本组完成，不重跑。

</details>

<a id="pd-v85"></a>

<details>
<summary>PD-V85｜第 8 步普通 TP1→TP1、D Graph push 生命周期</summary>

V84 生命周期与运行核查均通过后，复用同一 P/D 模型服务，新增 8002 push Router，
独立执行相同 7 项，改核查 P 推送/D 不拉取；再次要求断连实际 Graph 与 KV/工作区释放。
最后按 E09 修正路径 SIGTERM 排空 P/D，要求两个普通 TP 原生 shutdown 均 PASS、
shutdown_complete=true、请求 KV 和 Graph 资源清零，外层退出码均保留 143；
仅以 pidfd 清理本轮进程，出现强杀或残留则 FAIL。卸载不将仍存在的通信上下文工作区
当作本项要求清零的 Graph/KV 资源。

两方向共 14 项生命周期，另有 8 项编排/运行/卸载核查，共 22 项，未超 50 项；
总/子报告分别生成 Markdown/CSV/JSON/XLSX，失败保留证据与非零退出码。
本组不覆盖生成准确性、并发取消、精确传输在途取消、真实超时或性能；第 7 步仍暂停。
原 V08/V09 Eager 与 V82/V83 Attention 源端 Graph 组合已通过，不重复执行。
**服务器回传（2026-11-29）**：与 V84 同目录，push 7/7 PASS、子组退出码 0，
push_runtime 与 process_cleanup 均 PASS，总报告 8/8 PASS。断连 retries=0，
D Graph 捕获 +1、回放 +3、warmup +1、Eager Decode +0；全部请求、P/D 页与
D Graph 已释放，三个需计算阶段均 Prefill 完成。cleanup 记录 8 个 PID，
forced=[]、remaining=[]；按既定 process_cleanup 检查，P/D 正常卸载和外层
退出码 143 均通过。本次未单独贴总退出码、P/D shutdown 与服务退出码原文，
不声称代理读取过这些文件。按完整 PASS 报告与实际用例/清理证据，本项验收成功。

两方向共 14 项生命周期完成；累计本机 V72～V85 十四组合 130 项，E09 四项另计。
V84/V85 回传时，108 项 Graph 扩展批次剩余 94 项，不代表第 8 步全量剩余数；
当时建议的普通 TP1→TP2、P Eager/D Graph、Prefix/回传关闭 pull/push 各 7 项，
随后已由 V86/V87 验收成功。当前剩余范围以主表及 PD-28 盘点为准。

</details>

<a id="pd-v86"></a>

<details>
<summary>PD-V86｜第 8 步普通 TP1→TP2、D Graph pull 生命周期</summary>

2026-11-29 用户要求继续下一步。P=物理 GPU0 普通 TP1 Eager、D=物理 GPU1/2
普通 TP2 Graph；两端可见 GPU 顺序均 0/1/2，分别选逻辑设备 0 与 1,2；GPU3 不参与。
FP16、双端分页 128、预算 2048 Token，Prefix/回传关闭。复用 V66 产物、CUDA12.6/SM70
与已同步的 E09 停机修正，不更新 Git、不编译、不修改功能源码、不写 .sh。

沿用已通过 V84/V85 的后台编排，在新独立结果目录复制固定摘要 runner 并作精确适配。
启动前核查前组总退出码、8/8 PASS、两方向 7/7 PASS 与配对覆盖、P/D 正常卸载及清理；
阶段锁与公共锁避免重复，保留实时 GPU/端口/任务、源码差异与产物摘要核查。原报告不改，
已通过矩阵不重跑。本方向 7 项为 old_boot、expired、announce_only、source_ready、
target_ready、transfer_ready、client_disconnect；断连收到实际首 Token 后取消。
逐项核对身份、请求排空、P 单 rank/D 双 rank KV 页归还；四个配对阶段验证物理 UUID、
源完整 head、目标两分片无重叠连续覆盖与分页布局。需计算的三个阶段要求 P Prefill 完成。
断连要求 D 两 rank 实际 Graph 捕获/回放、无 Eager 回退、工作区释放；runtime 分别保存
两个 rank 的 Graph 与 NCCL 增量，并核查 D 拉取/P 未推送。

Python 仅用于服务入口和测试编排；正式调度、协议、KV 与资源管理由 C++ 实现，
模型计算、Graph 与 IPC 由 CUDA 路径执行。外层命令、生成 runner 的 Python AST、
Bash 语法与函数差异已静态核查，双 rank 断言已 Review；本地未编译、未运行原生或 GPU
测试。以上为命令交付时记录，后续服务器结果如下。

**服务器回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T071003Z_pd_v86_v87_tp1_tp2_graph_lifecycle_c205a32b`。
总报告 PASS、8/8 全部 PASS；pull 7/7 PASS、子组退出码 0。配置为 P=GPU0 TP1 Eager、
D=GPU1/2 TP2 Graph，分页 128/2048 Token，Prefix/回传关闭，与命令一致。四个配对阶段
P/D 副本索引均 0；需计算的三个阶段 Prefill 完成；全部请求、P/D 页与 D Graph 释放检查
通过。断连 retries=0，Graph 捕获 +1、回放 +3、warmup +1、Eager Decode +0。
pull_runtime PASS，按既定 runner 检查包含 D 双 rank Graph 增量一致、两 rank NCCL
计数增加、D 拉取/P 未推送及身份保持；本次没有单独贴 runtime 原文，不编造 NCCL 次数
或传输字节数。Git 为 `5a1a94c3c2bf6e7160226a7f61e6fd4559020161`、CUDA12.6/SM70，
源摘要与既定配置一致。本项按用户服务器回传约定范围验收成功，未由代理本地代跑。

</details>

<a id="pd-v87"></a>

<details>
<summary>PD-V87｜第 8 步普通 TP1→TP2、D Graph push 生命周期</summary>

V86 的生命周期与 runtime 均通过后，复用同一 P/D，启动临时 push Router，独立执行
相同 7 项并核查 P 推送/D 未拉取。最后 SIGTERM 排空，检查 P 单 rank、D 双 rank
正常卸载 PASS、shutdown_complete=true，全部请求 KV 与 Graph 资源归零，服务退出码
保留 143；pidfd 只管理本轮进程，强杀或残留均 FAIL。通信上下文工作区不混同于本项
必须释放的 KV/Graph 工作区。

两方向共 14 项生命周期，另 8 项编排/运行/清理核查，共 22 项；生成 Markdown、CSV、
JSON、XLSX、PID、完整命令、日志与退出码，失败保留部分报告并返回非零。
不包含生成准确性、并发取消、精确传输在途取消、真实超时或性能；第 7 步仍暂停。
**服务器回传（2026-11-29）**：与 V86 同目录，push 7/7 PASS、子组退出码 0，
push_runtime 与 process_cleanup 均 PASS。断连 retries=0，Graph 捕获 +1、回放 +3、
warmup +1、Eager Decode +0；需计算的三个阶段 Prefill 完成，全部请求与 KV/Graph
释放检查通过。cleanup 记录 9 个 PID，forced=[]、remaining=[]；按既定收尾断言，
P 单 rank/D 双 rank 正常卸载与服务退出码 143 检查通过。总退出码、原始 runtime、
P/D shutdown 和服务退出码文件本次未单独贴出，不声称读取过这些原文。本项按用户
完整 PASS 报告及实际子组/清理证据验收成功，本组完成，不重跑。

V86/V87 回传时，本机十六组合累计 144 项生命周期通过，E09 四项另计；108 项 Graph
扩展批次当时剩余 80 项。此后建议的普通 TP2→TP1 D Graph pull/push 各 7 项，
已由 V88/V89 验收成功。当前剩余范围以主表及 PD-28 盘点为准。

</details>

<a id="pd-v88"></a>

<details>
<summary>PD-V88｜第 8 步普通 TP2→TP1、D Graph pull 生命周期</summary>

2026-11-29 用户要求继续下一步。P=物理 GPU1/2 普通 TP2 Eager、D=物理 GPU0
普通 TP1 Graph；双端可见顺序均 0/1/2，分别选择逻辑设备 1,2 与 0，GPU3 不参与。
双端 FP16、分页 128、预算 2048 Token，Prefix/回传关闭。复用 V66 产物与已同步的
E09 停机修正；无 Git 更新、编译、功能源码或 .sh 改动。

从 V86/V87 已通过目录 `20261129T071003Z_pd_v86_v87_tp1_tp2_graph_lifecycle_c205a32b`
核对总退出码 0、8/8 PASS、两个子组各 7/7 PASS、配对覆盖、P/D 正常卸载与清理，
再校验固定 runner 摘要并在新目录精确适配。阶段锁、公共锁及后台 GPU/端口/任务核查
避免重复；保留已审查代码差异、修复摘要、产物摘要与依赖检查。仅 Markdown 的 Git
更新不因提交号变化误报；未知代码差异仍拒绝启动。

pull 独立 7 项：old_boot、expired、announce_only、source_ready、target_ready、
transfer_ready、client_disconnect。四个配对阶段核查源两 rank 的 UUID、连续无重叠
head 分片与目标完整 head，双方分页布局一致；三个需计算阶段要求真实 Prefill 完成。
逐项检查身份、请求排空、P 两 rank/D 单 rank 页归还；断连必须实际 D Graph 捕获、
回放且无 Eager 回退，并释放工作区。runtime 保存 P 两 rank NCCL 增量、D Graph
增量，核查 D 拉取/P 未推送及 P 三次实际 Prefill。

Python 负责服务入口和测试编排，正式调度/协议/KV/资源管理为 C++，模型计算、Graph
和 IPC 为 CUDA。命令与生成 runner 已 Review，通过 Python AST、Bash 语法、函数
差异及卡位/双 rank 断言静态检查。本地未编译、未加载原生扩展或执行 GPU 测试；
以上为命令交付时记录，后续服务器结果如下。

**服务器回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T072923Z_pd_v88_v89_tp2_tp1_graph_lifecycle_b5743ad7`。
总报告 PASS、8/8 全部 PASS；pull 7/7 PASS、子组退出码 0。配置为 P=GPU1/2 TP2 Eager、
D=GPU0 TP1 Graph，分页 128/2048 Token，Prefix/回传关闭。四个配对阶段 P/D 副本
均为 0；三个需计算阶段 Prefill 完成；全部请求、P/D 页及 D Graph 释放检查通过。
断连 retries=0，Graph 捕获 +1、回放 +3、warmup +1、Eager Decode +0。
pull_runtime PASS，按既定 runner 包含 P 两 rank NCCL 增加、D 拉取/P 未推送及
身份保持核查；源 head 分片与目标覆盖由生命周期断言核查。runtime 统计原文未贴出，
不编造 NCCL 次数或传输字节数。Git 为 `5a1a94c3c2bf6e7160226a7f61e6fd4559020161`、
CUDA12.6/SM70，修复与生命周期源摘要一致。本项依据用户服务器报告验收成功，未本地代跑。

</details>

<a id="pd-v89"></a>

<details>
<summary>PD-V89｜第 8 步普通 TP2→TP1、D Graph push 生命周期</summary>

V88 生命周期和 runtime 均通过后，复用模型服务并启动临时 push Router，独立执行
相同 7 项，改查 P 推送/D 未拉取。最终 SIGTERM 排空，要求 P 两 rank Eager 与
D 单 rank Graph 正常卸载、KV/Graph 资源清零、服务保留退出码 143；pidfd 只管理
本轮进程，强杀或残留均 FAIL。通信上下文工作区不作为 KV/Graph 工作区误判。

两方向 14 项生命周期加 8 项编排/运行/清理核查，共 22 项；后台保存 PID、完整命令、
stdout/stderr、退出码及 Markdown/CSV/JSON/XLSX 报告，失败保留已执行结果。
不含生成准确性、并发取消、精确传输在途取消、真实超时或性能；第 7 步继续暂停。
**服务器回传（2026-11-29）**：与 V88 同目录，push 7/7 PASS、子组退出码 0；
push_runtime、process_cleanup 均 PASS，总编排 8/8 PASS。断连 retries=0，Graph
捕获 +1、回放 +3、warmup +1、Eager Decode +0；三次需计算阶段 Prefill 完成，
全部请求及 P/D KV、D Graph 释放检查通过。cleanup 记录 9 个 PID，forced=[]、
remaining=[]；按既定收尾断言，P 两 rank/D 单 rank 正常卸载及服务退出码 143 检查
通过。总退出码、原始 runtime、shutdown 及服务退出码本次未单独贴出，不声称读取
这些原文；依据用户完整 PASS 报告与子组/清理证据，本项验收成功，完成后不重跑。

V88/V89 回传时，本机累计 158 项生命周期，108 项 Graph 扩展批次完成 42 项；
此为历史进度。后续 V90/V91 已通过，当前状态以主表及 PD-28 剩余量盘点为准。

</details>

<a id="pd-v90"></a>

<details>
<summary>PD-V90｜第 8 步普通 TP1→DP2×TP1、D Graph pull 生命周期</summary>

2026-11-29 用户要求继续下一步。P=GPU0 普通 TP1 Eager，D=GPU1/2 两个独立 TP1
Graph 副本，普通进程 DP2、load 路由；P 可见顺序 0/1/2，D 为 1/2/0，均保留三卡
可见供正式 IPC 查询，GPU3 不参与。双端 FP16、分页 128、预算 2048 Token，
Prefix/回传关闭。复用 V66 产物、CUDA12.6/SM70 和已同步的 E09 停机修正。

完整 inline 命令核对 V88/V89 的总退出码、8/8 PASS、子组各 7/7 PASS、配对覆盖、
正常卸载和清理；校验固定 runner 摘要后在新目录适配。保留阶段/公共锁与已有目录
检查，后台确认任务、GPU、端口空闲，以及产物和已审查代码一致。设备规划与模型启动
分别记录，D 两副本物理 UUID 须为 GPU1/2，模式为普通 DP2×TP1、load。

每方向 11 项：old_boot、expired、announce_only 各一次，source_ready、target_ready、
transfer_ready、client_disconnect 各两次。每个配对/断连场景必须实际覆盖 D 副本 0/1；
核对 P/D 配对一致、UUID、完整 head 和分页布局，未选中 D 副本状态与页占用不变。
需计算阶段要求 P 实际 Prefill；runtime 要求本方向六次完成，两个 D 副本各对应三次。
两条断连分别要求选中副本 Graph 捕获/warmup +1、实际回放、无 Eager 回退并释放工作区；
两个副本各自校验，不将一个副本的通过扩大为另一个通过。逐项检查请求排空和所有
副本的 KV 页归还；pull runtime 核查 D 拉取/P 未推送、身份保持及各副本 Graph 增量。

Python 用于服务入口和测试编排；正式调度/协议/KV/资源管理为 C++，计算、Graph 与
IPC 为 CUDA。命令及生成 runner 已 Review，Python AST、Bash 语法、配置/覆盖/卸载
断言及函数差异静态检查通过；本地未编译、未加载原生扩展或运行 GPU 测试。
命令交付阶段仅准备命令及更新 TODO，没有功能源码、.sh、Git 同步或代为启动操作。

**服务器回传（2026-11-29）**：用户报告目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T074400Z_pd_v90_v91_tp1_dp2_graph_lifecycle_2a5a1a96`，
pull 11/11 PASS、子组退出码 0，pull_runtime PASS，总编排 8/8 PASS。四个配对/断连
场景分别覆盖 D 副本 0/1；需计算场景 P 实际 Prefill 完成，未选中副本不变，所有请求、
P/D KV 页和 D Graph 工作区均释放。两个断连各 retries=0、Graph 捕获 +1、回放 +3、
warmup +1、Eager Decode +0。配置为 P=GPU0 TP1 Eager，D=GPU1/2 普通 DP2×TP1
Graph、load，Prefix/回传关闭；Git 为 `5a1a94c3c2bf6e7160226a7f61e6fd4559020161`，
CUDA12.6/SM70。本项依据用户完整 PASS 报告验收成功；共同收尾证据见 V91。
本次仅登记服务器结果，未在本地编译或执行 GPU 测试。

</details>

<a id="pd-v91"></a>

<details>
<summary>PD-V91｜第 8 步普通 TP1→DP2×TP1、D Graph push 生命周期</summary>

V90 生命周期和 runtime 均通过后，复用模型并启动临时 push Router，独立执行相同
11 项，改查 P 推送/D 未拉取。最后 SIGTERM 排空；P 单会话与 D 两个独立会话均须
正常卸载、KV/Graph 归零、服务保留退出码 143。D 的两份原生 shutdown 分别检查，
汇总保存副本索引、原始文件路径和完整卸载证据；缺任一份则 FAIL。pidfd 仅管理本轮
进程，强杀或残留均 FAIL，不混淆通信上下文工作区与必须释放的 KV/Graph 工作区。

两方向共 22 项生命周期，另 8 项编排/运行/清理核查，共 30 项；全部后台运行并记录
PID、完整命令、stdout/stderr、退出码和 Markdown/CSV/JSON/XLSX，失败保留部分报告。
仅为顺序执行的双副本隔离与生命周期验收，不覆盖生成准确性、并发/精确在途取消、
真实超时或性能；第 7 步仍暂停。

**服务器回传（2026-11-29）**：与 V90 同目录，push 11/11 PASS、子组退出码 0；
push_runtime、process_cleanup 均 PASS，总编排 8/8 PASS。四个配对/断连场景分别
覆盖 D 副本 0/1，非目标副本不变；需计算场景 Prefill 完成，所有请求及 KV/Graph
释放通过。两个断连各 retries=0、Graph 捕获 +1、回放 +3、warmup +1、Eager Decode +0。
cleanup 记录 10 个 PID，forced=[]、remaining=[]；按既定收尾断言，P 单会话及 D 两个
独立原生会话正常卸载、资源归零及服务退出码 143 检查通过。总退出码、原始 runtime、
shutdown 和服务退出码本次未单独贴出，不声称读取这些原文；依据用户完整 PASS 报告
与子组/清理证据，本项验收成功，原报告保留，完成后不重跑。
本轮仅更新 TODO，未修改功能代码、编译或启动下一任务；当前累计与剩余量见主表及 PD-28。

</details>

<a id="pd-v92"></a>

<details>
<summary>PD-V92｜第 8 步普通 DP2×TP1→TP1、D Graph pull 生命周期</summary>

2026-11-29 用户要求继续。P=GPU1/2 两个独立普通 TP1 Eager 副本，load 路由；
D=GPU0 普通 TP1 Graph。P 可见顺序 1/2/0，D 为 0/1/2，GPU3 不参与。
双端 FP16、分页 128、预算 2048 Token，Prefix/回传关闭；复用 V66 产物与停机修正。

完整 inline 命令先核对 V90/V91 总/子组退出码、8/8 编排及各 11/11 生命周期 PASS、
双目标覆盖、正常卸载、清理和固定 runner 摘要，再于新目录适配。保留阶段/公共锁、
重复目录及实时任务/GPU/端口空闲检查；产物、已审查源码与设备规划通过后才启动模型。
每方向 11 项：old_boot、expired、announce_only 各一次；source_ready、target_ready、
transfer_ready、client_disconnect 各两次，逐场景要求 P 副本 0/1 均覆盖。校验配对
UUID/head/分页布局、未选中 P 副本状态不变、请求与全部 KV 页释放。每方向两个 P
副本须各完成三次实际 Prefill；两次断连分别要求 D Graph 捕获/warmup +1、实际回放、
Eager Decode +0 并释放工作区。pull 核查 D 拉取/P 未推送，身份及配置保持。

正式调度/协议/KV/资源管理为 C++，计算、Graph、IPC 为 CUDA；Python 仅用于服务
入口与测试编排。命令及生成 runner 已 Review，Python AST、Bash 语法、函数差异、
配置/双源覆盖/正常卸载与既有保护保留的静态核查通过。本地未编译或执行 GPU 测试；
命令交付阶段未修改功能源码、.sh 或执行 Git 同步。

**服务器回传（2026-11-29）**：用户报告目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T081610Z_pd_v92_v93_dp2_tp1_graph_lifecycle_fec5f05c`，
pull 11/11 PASS、子组退出码 0；pull_runtime PASS，总编排 8/8 PASS。四个配对/断连
场景分别覆盖 P 副本 0/1，目标均为 D 副本 0；需计算场景双源实际 Prefill 完成，未选中
P 副本状态不变，所有请求、P/D KV 页和 D Graph 工作区均释放。两个断连各 retries=0、
Graph 捕获 +1、回放 +3、warmup +1、Eager Decode +0。配置为 P=GPU1/2 普通
DP2×TP1 Eager、load，D=GPU0 TP1 Graph，Prefix/回传关闭；Git 为
`5a1a94c3c2bf6e7160226a7f61e6fd4559020161`，CUDA12.6/SM70。
本项依据用户完整 PASS 报告验收成功；共同收尾证据见 V93。

</details>

<a id="pd-v93"></a>

<details>
<summary>PD-V93｜第 8 步普通 DP2×TP1→TP1、D Graph push 生命周期</summary>

V92 生命周期及 runtime 通过后复用模型，启动临时 push Router，独立执行相同 11 项，
改查 P 推送/D 未拉取。共同收尾 SIGTERM 排空，分别核查 P 两个独立原生会话和 D
单会话的正常卸载、KV/Graph 归零及服务退出码 143；P 两份证据缺任一份则 FAIL。
pidfd 只管理本轮进程，强杀或残留均 FAIL，保留异常与历史结果。
两方向 22 项生命周期加 8 项编排/运行/清理，共 30 项；后台记录 PID、完整命令、
stdout/stderr、最终退出码及 Markdown/CSV/JSON/XLSX，失败尽量保留已执行报告。
范围为顺序执行的双源副本生命周期，不含生成准确性、并发/精确在途取消、真实超时
或性能；第 7 步继续暂停。

**服务器回传（2026-11-29）**：与 V92 同目录，push 11/11 PASS、子组退出码 0；
push_runtime、process_cleanup 均 PASS，总编排 8/8 PASS。四个配对/断连场景均覆盖
P 副本 0/1，需计算场景 Prefill 完成，未选中 P 不变，全部请求与 KV/Graph 释放通过；
两个断连各 retries=0、Graph 捕获 +1、回放 +3、warmup +1、Eager Decode +0。
cleanup 记录 10 个 PID，forced=[]、remaining=[]；按既定收尾断言，两个独立 P 会话
及 D 单会话正常卸载、KV/Graph 归零和服务退出码 143 检查通过。总退出码、原始
runtime、shutdown 及服务退出码本次未单独贴出，不声称读取这些原文；依据用户完整
PASS 报告与子组/清理证据，本项验收成功，原报告保留，完成后不重跑。
本轮仅登记服务器结果，未修改功能代码、编译或启动下一任务；当前累计与剩余量见主表
及 PD-28 剩余量盘点。

</details>

<a id="pd-v94"></a>

<details>
<summary>PD-V94｜第 8 步普通 TP1→Attention DP2/EP2、D Graph pull 生命周期</summary>

2026-11-29 用户要求继续。P=GPU0 普通 TP1 Eager，D=GPU1/2 Attention DP2/EP2、
Attention TP1、load、Graph；P 可见顺序 0/1/2，D 为 1/2/0，GPU3 不参与。
FP16，P 分页 128/预算 2048 Token，D 连续 KV，Prefix/回传关闭；复用 V66 产物与
已同步停机修正。正式调度/协议/KV/资源管理为 C++，计算/Graph/IPC 为 CUDA，
Python 仅用于服务入口及测试编排。

完整 inline 命令核对 V92/V93 总/子组退出码、8/8 编排与各 11/11 生命周期 PASS、
双源覆盖、正常卸载及清理；校验其 runner 和随任务保存的 V90/V91 模板摘要后在新目录
适配。保留重复目录、阶段/公共锁、实时任务/GPU/端口空闲、产物/代码及设备规划检查。
每方向 11 项：3 项服务级检查一次，source_ready、target_ready、transfer_ready、
client_disconnect 四场景各两次，实际覆盖 D 副本 0/1；校验配对 UUID/完整 head、
分页到连续 KV、P 六次实际 Prefill 和每个 D 目标三次配对。未选中 D 核查请求状态及
传输预算不变；共享 EP 组 worker 身份、两个 rank 的 Graph 计数另行一致性检查。

Attention 固定 KV 与 Graph 在模型生命周期内保留，不能套用普通 TP 的请求结束即
释放 Graph 断言：对应实现见 [qwen3_layer.cu:975](../src/distributed/qwen3_layer.cu#L975)
的 ReserveMoeKV、[第 1421 行 StepMoe](../src/distributed/qwen3_layer.cu#L1421)、
[第 1568 行 EndRequest](../src/distributed/qwen3_layer.cu#L1568) 与
[第 1756 行 Clear](../src/distributed/qwen3_layer.cu#L1756)。
逐项要求活动请求字段归零、传输预算归还；首次 Decode
全组各捕获/warmup 一次，后续断连及 push 复用，两个 rank 回放增加、Eager Decode
不增加，已有 Graph/固定 KV 缓存大小保持且受正式上界约束。报告区分请求释放、
模型缓存保留与正常卸载清零，不把未选中 Attention rank 参与 EP 回放误判为隔离失败。

命令交付阶段：命令及生成 runner 已 Review，Python AST、Bash 语法、函数差异、参数、
用例数量及既有保护保留的静态核查通过；本地未编译或运行 GPU 测试，未修改功能源码、
.sh 或执行 Git 同步。

**服务器回传（2026-11-29）**：用户报告目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T083834Z_pd_v94_v95_tp1_ep2_graph_lifecycle_29e26e97`，
pull 11/11 PASS、子组退出码 0，pull_runtime PASS，总编排 8/8 PASS。四个配对/断连
场景均覆盖 D 副本 0/1，未选中副本请求状态不变；请求 KV、传输预算和 P 页释放均通过。
已贴原始 runtime：P 实际 Prefill 6 次、双目标各 3 次；分页到连续 KV，D 拉取增加
96 批/3145728 字节，P 传输增量为 0。共享 EP 组两个 worker 身份一致，Graph 捕获
+1、回放 +6、warmup +1、Eager Decode +0；首个断连捕获 1 次、回放 3 次，第二个
断连复用 Graph、回放 3 次，两次 retries 均为 0。计数按共享组两个 rank 检查，不能
当作仅目标副本执行；本报告未提供直接 EP 集合通信计数，不推断其通信量。
两 rank 在请求结束后均保留模型缓存：Graph workspace_bytes=6020514、
reserved_kv_bytes=402653184，供后续请求复用；活动请求与传输占用已释放。
配置与上述命令一致，Git 为 `5a1a94c3c2bf6e7160226a7f61e6fd4559020161`，
CUDA12.6/SM70。依据用户服务器结果，本项验收成功；共同卸载证据见 V95。

</details>

<a id="pd-v95"></a>

<details>
<summary>PD-V95｜第 8 步普通 TP1→Attention DP2/EP2、D Graph push 生命周期</summary>

V94 生命周期和 runtime 通过后复用模型并启动临时 push Router，独立执行同样 11 项，
检查 P 推送/D 未拉取及全组 Graph 继续复用。共同收尾先 SIGTERM 排空，再检查 P
普通 TP 会话和 D EP 组唯一正常卸载记录：D 两 rank 的活动请求、固定 KV、Graph
工作区及计数全部归零；P 页池/Graph 归零，两端服务保留退出码 143。pidfd 仅管理
本轮进程，强杀、残留或缺失卸载证据均 FAIL；不把通信上下文工作区误作模型缓存泄漏。
两方向 22 项生命周期加 8 项编排/运行/清理共 30 项，后台保存 PID、完整命令、日志、
最终退出码和 Markdown/CSV/JSON/XLSX，失败保留已执行报告。范围不含生成准确性、
并发/精确在途取消、真实超时或性能；第 7 步仍暂停。这是此前列明的 108 项 Graph
扩展批次的最后一组；该批次完成不代表第 8 步全部扩展范围结束。

**服务器回传（2026-11-29）**：与 V94 同目录，push 11/11 PASS、子组退出码 0，
push_runtime、process_cleanup 均 PASS，总编排 8/8 PASS。四个场景覆盖双目标副本，
每方向 P Prefill 6 次、双目标各 3 次；P 推送增加 96 批/3145728 字节，D 传输增量为 0。
已贴 runtime 证明复用同一 EP 组与 Graph：捕获/warmup 增量均 0、回放 +6、Eager
Decode +0，两 rank 模型缓存大小与 pull 后相同；两个断连各回放 +3、retries=0。

已贴 D 原始卸载记录来自本轮 `d/native/20261129T084007Z_pd_72c04182/ep/shutdown.json`：
ready 为 qwen_moe_attention_dp_ep、model_load_count=1、两个 rank；shutdown 为
PASS、shutdown_complete=true，两个 rank 的活动请求、固定 KV、Graph 工作区及
计数均归零，Prefix 关闭且缓存为 0。allreduce.workspace_bytes=388 属通信上下文，
不作为模型 Graph/KV 泄漏。cleanup 记录 9 个 PID，forced=[]、remaining=[]。
P 正常卸载和两端服务退出码 143 按既定 process_cleanup 断言检查通过；本次总退出码、
P shutdown 及服务退出码原文未单独贴出，不声称读取这些原文。依据用户完整 PASS
报告、子组退出码、原始 runtime、D shutdown 与清理证据，本项验收成功，完成不重跑。
本轮仅更新 TODO，未修改功能源码/.sh、编译或启动下一任务；累计与剩余范围见主表
及 PD-28 盘点。

</details>

<a id="pd-v96"></a>

<details>
<summary>PD-V96｜第 8 步普通 TP1→TP1、P Prefix 开启 pull 生命周期</summary>

2026-11-29 用户要求继续。首组仅开启 P Prefix：P=GPU1 普通 TP1 Eager，D=GPU0
普通 TP1，Graph 开启、Prefix 关闭，回传关闭；双端 FP16、分页 128、预算 2048 Token，GPU3
不参与。复用 V66 产物及已同步正常停机修正；无需 Git 更新或重新编译。
正式计算/Graph/IPC 为 C++/CUDA，调度、KV 与缓存资源管理为 C++，Python 仅负责
服务入口和测试编排。当前范围不要求 D 前缀命中，不扩大为双端缓存验收。

先核对 V94/V95 总/子组退出码与 PASS、双目标覆盖、正常卸载/清理及 runner 摘要，
再复用已通过 V84/V85 的确定摘要模板；仅在新结果目录生成 runner，不修改旧结果。
保留阶段锁/公共锁、重复目录、当前任务/GPU/端口空闲、产物与代码版本检查。
Prompt 由 E08 已验证 Token ID 循环到 257 个并保存，低于长 Prompt 阈值 512；
生命周期辅助代码仅在本轮归档副本中将两处 128 Token 截取调整为 257，正式接口不变。

每方向独立 9 项：prefix_prime、old_boot、expired、announce_only、source_ready、
target_ready、transfer_ready、client_disconnect、prefix_reuse_after_cancel。
首尾两项各通过 Router 正式入口生成 8 个实际 Token，核查输出长度/合法性、传输完成
及释放；不做生成准确性或性能比较。pull 首次缓存预热为冷启动，后续四次 Prefill
每次实际复用 256 Token、重算 1 Token；逐次核查原生 lookup/hit/reused 计数、完整
前缀目录与缓存大小稳定。取消后活动页及传输引用必须归零，有效缓存继续保留；可淘汰
缓存页计入可用页，不能把 free_pages 等于总页数解释成缓存内容已经消失。
D Graph 实际捕获/回放且无 Eager 回退，配对 UUID/head、身份、传输方向与请求释放
继续检查；正常卸载时再验证 P 前缀/页池与 D KV/Graph 资源归零。

命令及生成 runner 已 Review；修正正常请求 error 字段为空字符串的判定后再次检查，
Python AST、Bash 语法、生成代码、配置/用例展开与既有保护保留检查通过。
命令交付阶段本地未编译或运行模型/GPU，未写 .sh 或启动服务器任务。

**用户确认（2026-11-29）**：用户单独回传“第8步 PD-V96/V97 TP1→TP1 P Prefix
生命周期: PASS”。按事先确定的 pull/push 各 9 项与共同运行/正常卸载范围验收成功，
依据为本组明确确认，不再依赖 V98/V99 命令前置检查的间接线索。
原运行目录为
`/home/project/vllm_fastllm/test/distributed/results/20261129T085628Z_pd_v96_v97_tp1_prefix_lifecycle_b0f2100c`。
此前再次执行启动命令仅触发防重退出，未创建新任务；本组完成不重跑。
本次回传为 PASS 标题，未提供逐项表、退出码、runtime、shutdown 或清理日志原文；
不声称代理执行了测试或读到这些材料，不把计划计数写成实测值。

</details>

<a id="pd-v97"></a>

<details>
<summary>PD-V97｜第 8 步普通 TP1→TP1、P Prefix 开启 push 生命周期</summary>

V96 生命周期与 runtime 通过后复用相同模型及 P 前缀缓存，启动临时 push Router，
独立执行相同 9 项。五次 Prefill 均须命中 256 Token，P 推送增量为正、D 拉取增量为零；
缓存目录/大小保持、活动请求释放，取消后的末次正常请求仍可复用。共 18 项独立用例，
另 8 项编排/运行/清理，展开 26 项未超 50；后台记录 PID、完整命令、stdout/stderr、
最终退出码，报告包含 Markdown/CSV/JSON/XLSX，任何失败返回非零并保留已执行结果。
共同收尾使用 pidfd 仅清理本轮进程，SIGTERM 正常卸载、P 前缀/页池与 D KV/Graph
归零、服务退出码 143、无强杀/残留均为通过条件。
本组不含双端 Prefix、其他拓扑、并发/精确在途取消、真实超时、生成准确性或性能；
第 7 步继续暂停。2026-11-29 用户单独确认同组总报告 PASS，本项按既定 push 9 项
与共同收尾范围验收成功；证据来源及未回传原文的边界同 V96，两方向完成不重跑。

</details>

<a id="pd-v98"></a>

<details>
<summary>PD-V98｜第 8 步普通 TP1→TP1、P Prefix 开启/D Eager pull 生命周期</summary>

命令交付历史：2026-11-29 本组曾提前交付，用户澄清当时上一个 PASS 为 V94/V95，
随后校正为先 V96/V97；本组当时保留为后续候选。其后用户已确认本组 PASS，见下方。
本组命令直接读取服务器唯一 V96/V97 目录，核查总编排 8/8、两方向各 9/9、全部退出码、
缓存命中计数、实际 Graph、配对覆盖及正常卸载/清理。前组仍运行或未通过则直接
停止，不新建本组目录、不等待后台自动重试、不重跑前组；用户可在前组完成后执行。

P=GPU1、D=GPU0 普通 TP1，双端 Eager；仅 P Prefix 开启，D Prefix/回传关闭；
FP16、页长 128、预算 2048 Token、固定 257 Token，与 V96/V97 相同。保留每方向
缓存预热、7 项生命周期及取消后复用共 9 项；本组核查 D 的 Graph 捕获/回放/warmup
均为零且 Eager Decode 实际增加：首尾完整请求各至少 8 次、断连至少 1 次，每方向
至少 17 次。P 实际命中 256 Token、活动占用归零/有效前缀保留、传输方向及正常卸载
要求不变。正式计算/IPC 为 C++/CUDA，调度、KV/缓存与资源管理为 C++，Python 为
服务入口和测试编排；不含生成准确性、并发/精确在途取消、真实超时或性能。

仅使用摘要匹配的 V96/V97 runner 在新目录生成本组代码，保留公共/阶段锁、重复目录、
实时 GPU/端口/任务、产物与版本检查；不执行 Git 更新、编译或修改 .sh/功能源码。
命令与生成 runner 已 Review，Python AST、Bash 语法、配置、26 项展开及既有保护
保留的静态检查通过；命令准备阶段本地未运行 GPU/模型。

**用户确认（2026-11-29）**：用户明确贴出“第8步 PD-V98/V99 TP1→TP1 P Prefix/D Eager
生命周期: PASS”及“PD 验证：PASS”。按事先确定的两方向各 9 项生命周期与共同运行/
卸载范围，本项验收成功；不因回传简略而扩大或改变既定验收条件。
本次未提供运行目录、逐项表、子组/总退出码、runtime、shutdown 或清理日志原文；
不声称已读取这些材料，不将预期命中次数、Eager 次数、PID 数量写成实测值。
依据为用户明确确认，不是代理在本地或服务器执行。本组完成不重跑；V96/V97
随后也由用户单独确认，详见各自条目的证据说明。

</details>

<a id="pd-v99"></a>

<details>
<summary>PD-V99｜第 8 步普通 TP1→TP1、P Prefix 开启/D Eager push 生命周期</summary>

V98 生命周期及 runtime 通过后复用模型与缓存，独立执行相同 9 项并核查 P 推送、
D 未拉取；五次 Prefill 均实际命中 256 Token，Eager 执行、取消后保留复用与释放通过
后，SIGTERM 正常卸载并核查 P 前缀/页池及 D KV 归零、服务退出码 143、无强杀/残留。
两方向 18 项加 8 项编排/运行/清理共 26 项；后台记录 PID、完整命令、日志、最终
退出码与 Markdown/CSV/JSON/XLSX，失败保留部分报告并返回非零。
**用户确认（2026-11-29）**：同 V98，用户明确回传本组总报告 PASS 及 PD 验证 PASS，
按既定 push 9 项与共同收尾范围验收成功。本次仅有 PASS 标题，证据边界同 V98；
不编造未提供的目录、退出码或实测计数。两方向确认 18 项；V96/V97 的 D Graph
配置随后也由用户单独确认，其 18 项与本组分别计数，累计及剩余范围见主表。
已完成的 108 项 Graph 扩展批次不变，第 7 步继续暂停；完成项不重跑。

</details>

<a id="pd-v100"></a>

<details>
<summary>PD-V100｜第 8 步普通 TP1→TP2、P Prefix 开启 pull 生命周期</summary>

2026-11-29 用户明确回传“第8步 PD-V100 TP1→TP2 P Prefix pull 生命周期: PASS”。
按事先确定的 9 项生命周期及运行/正常卸载范围验收成功，依据为用户确认，非代理实跑。
配置：P=GPU0 TP1 Eager/Prefix 开启，D=GPU1/2 TP2 Graph 开启/Prefix 关闭，回传关闭；
FP16、页长 128、预算 2048 Token、固定 257 Token Prompt。
9 项为缓存预热、old_boot、expired、announce_only、source_ready、target_ready、
transfer_ready、client_disconnect、取消后缓存复用；另有 5 项编排检查。
约定范围包括 P 实际缓存命中与保留、D 双 rank Graph/NCCL、分片配对、D 拉取、
活动占用释放及正常卸载。生命周期增加 9 项，编排检查不重复计入该完成量。
本次仅提供 PASS 标题，未提供运行目录、逐项表、退出码、runtime、shutdown 或清理
日志原文；不编造实测次数、退出码或 PID 数量。完成不重跑；不扩大为第 7 步生成
准确性、第 8 步全量或性能验收通过。

</details>

<a id="pd-v101"></a>

<details>
<summary>PD-V101｜第 8 步普通 TP1→TP2、P Prefix 开启 push 生命周期</summary>

2026-11-29 用户明确回传“第8步 PD-V101 TP1→TP2 P Prefix push 生命周期: PASS”。
按事先确定的 9 项生命周期及运行/正常卸载范围验收成功，依据为用户确认，非代理实跑。
配置：P=GPU0 TP1 Eager/Prefix 开启，D=GPU1/2 TP2 Graph 开启/Prefix 关闭，回传关闭；
FP16、页长 128、预算 2048 Token、固定 257 Token Prompt，与 V100 独立启动和收尾。
9 项为缓存预热、old_boot、expired、announce_only、source_ready、target_ready、
transfer_ready、client_disconnect、取消后缓存复用；另有 5 项编排检查。
约定范围包括 P 实际缓存命中与保留、D 双 rank Graph/NCCL、分片配对、P 推送、
活动占用释放及正常卸载。生命周期增加 9 项，编排检查不重复计入该完成量。
本次仅提供 PASS 标题，未提供运行目录、逐项表、退出码、runtime、shutdown 或清理
日志原文；不编造实测次数、退出码或 PID 数量。完成不重跑；不扩大为第 7 步生成
准确性、第 8 步全量或性能验收通过。

</details>

<a id="pd-v102"></a>

<details>
<summary>PD-V102｜第 8 步普通 TP1→TP2、P Prefix 开启/D Eager pull 生命周期</summary>

2026-11-29 用户明确回传“第8步 PD-V102 TP1→TP2 P Prefix/D Eager pull 生命周期: PASS”。
按事先确定的 9 项生命周期及运行/正常卸载范围验收成功，依据为用户确认，非代理实跑。
配置：P=GPU0 TP1 Eager/Prefix 开启，D=GPU1/2 TP2 Eager/Prefix 关闭，回传关闭；
FP16、页长 128、预算 2048 Token、固定 257 Token Prompt，独立启动和收尾。
9 项为缓存预热、old_boot、expired、announce_only、source_ready、target_ready、
transfer_ready、client_disconnect、取消后缓存复用；另有 5 项编排检查。
约定范围包括 P 实际缓存命中与保留、D 双 rank Eager/NCCL、Graph 未启用、
分片配对、D 拉取、活动占用释放及正常卸载。生命周期增加 9 项，编排检查不重复计入。
本次仅提供 PASS 标题，未提供运行目录、逐项表、退出码、runtime、shutdown 或清理
日志原文；不编造实测次数、退出码或 PID 数量。完成不重跑；不扩大为第 7 步生成
准确性、第 8 步全量或性能验收通过。

</details>

<a id="pd-v103"></a>

<details>
<summary>PD-V103｜第 8 步普通 TP1→TP2、P Prefix 开启/D Eager push 生命周期</summary>

2026-11-29 用户明确回传“第8步 PD-V103 TP1→TP2 P Prefix/D Eager push 生命周期: PASS”。
按事先确定的 9 项生命周期及运行/正常卸载范围验收成功，依据为用户确认，非代理实跑。
配置：P=GPU0 TP1 Eager/Prefix 开启，D=GPU1/2 TP2 Eager/Prefix 关闭，回传关闭；
FP16、页长 128、预算 2048 Token、固定 257 Token Prompt，与 V102 独立启动和收尾。
9 项为缓存预热、old_boot、expired、announce_only、source_ready、target_ready、
transfer_ready、client_disconnect、取消后缓存复用；另有 5 项编排检查。
约定范围包括 P 实际缓存命中与保留、D 双 rank Eager/NCCL、Graph 未启用、
分片配对、P 推送、活动占用释放及正常卸载。生命周期增加 9 项，编排检查不重复计入。
本次仅提供 PASS 标题，未提供运行目录、逐项表、退出码、runtime、shutdown 或清理
日志原文；不编造实测次数、退出码或 PID 数量。完成不重跑；不扩大为第 7 步生成
准确性、第 8 步全量或性能验收通过。

</details>

<a id="pd-v104"></a>

<details>
<summary>PD-V104｜第 8 步普通 TP2→TP1、P Prefix 开启 pull 生命周期</summary>

2026-11-29 用户明确回传“第8步 PD-V104 TP2→TP1 P Prefix pull 生命周期: PASS”。
按事先确定的 9 项生命周期及运行/正常卸载范围验收成功，依据为用户确认，非代理实跑。
配置：P=GPU1/2 TP2 Eager/Prefix 开启，D=GPU0 TP1 Graph 开启/Prefix 关闭，回传关闭；
FP16、页长 128、预算 2048 Token、固定 257 Token Prompt，独立启动和收尾。
9 项为缓存预热、old_boot、expired、announce_only、source_ready、target_ready、
transfer_ready、client_disconnect、取消后缓存复用；另有 5 项编排检查。
约定范围包括 P 双 rank 实际缓存命中、缓存保留与 NCCL、源分片配对、D 拉取、
D Graph 实际执行、各 rank 活动占用释放及正常卸载。生命周期增加 9 项，编排检查不重复计入。
本次仅提供 PASS 标题，未提供运行目录、逐项表、退出码、runtime、shutdown 或清理
日志原文；不编造实测次数、退出码或 PID 数量。完成不重跑；不扩大为第 7 步生成
准确性、第 8 步全量或性能验收通过。

</details>

<a id="pd-v105"></a>

<details>
<summary>PD-V105｜第 8 步普通 TP2→TP1、P Prefix 开启 push 生命周期</summary>

2026-11-29 用户明确回传“第8步 PD-V105 TP2→TP1 P Prefix push 生命周期: PASS”。
按事先确定的 9 项生命周期及运行/正常卸载范围验收成功，依据为用户确认，非代理实跑。
配置：P=GPU1/2 TP2 Eager/Prefix 开启，D=GPU0 TP1 Graph 开启/Prefix 关闭，回传关闭；
FP16、页长 128、预算 2048 Token、固定 257 Token Prompt，与 V104 独立启动和收尾。
9 项为缓存预热、old_boot、expired、announce_only、source_ready、target_ready、
transfer_ready、client_disconnect、取消后缓存复用；另有 5 项编排检查。
约定范围包括 P 双 rank 实际缓存命中、缓存保留与 NCCL、源分片配对、P 推送、
D Graph 实际执行、各 rank 活动占用释放及正常卸载。生命周期增加 9 项，编排检查不重复计入。
首次仅提供 PASS 标题；随后 V106 只读排障补充本项目录
`test/distributed/results/20261129T101449Z_pd_v105_tp2_tp1_prefix_push_1dc25fa0`、
总退出码 0，test.pid=22127、supervisor.pid=22126 已不存在或不可读。
逐项表、runtime、shutdown 或清理日志原文尚未贴出，不编造实测次数。
完成不重跑；不扩大为第 7 步生成准确性、第 8 步全量或性能验收通过。

</details>

<a id="pd-v106"></a>

<details>
<summary>PD-V106｜第 8 步普通 TP2→TP1、P Prefix 开启/D Eager pull 生命周期</summary>

既定范围为 P=GPU1/2 TP2 Eager/Prefix 开启、D=GPU0 TP1 Eager/Prefix 关闭，
回传关闭；FP16、页长 128、预算 2048 Token、固定 257 Token Prompt。
包含 9 项生命周期及 5 项编排核查，要求 P 双 rank 缓存命中/保留与 NCCL、
源分片配对、D 拉取及实际 Eager、活动占用释放与正常卸载；不验生成准确性或性能。
9 项为缓存预热、old_boot、expired、announce_only、source_ready、target_ready、
transfer_ready、client_disconnect、取消后缓存复用。

2026-11-29 用户在续验命令后明确回传“第8步 PD-V106 TP2→TP1 P Prefix/D Eager pull
生命周期: PASS”，按上述既定范围验收成功，来源为用户确认，非代理实跑。
本次仅有 PASS 标题，未贴续验目录、逐项表、总/子组退出码、runtime、shutdown 或
清理日志原文；不编造实测次数、退出码或 PID。生命周期增加 9 项，编排检查不重复
计入；本机 V72～V106 累计 323 项，完成不重跑，不扩大为第 8 步全量验收。

以下为原启动失败与排障历史，原报告及退出码保留：
2026-11-29 用户首次回传总报告 FAIL，目录为
`test/distributed/results/20261129T101857Z_pd_v106_tp2_tp1_prefix_eager_pull_fd5f6dc6`。
已报告 2/5 项编排：preflight 为 `OSError: [Errno 98] Address already in use`，
process_cleanup 为 PASS。启动检查中止，未进入 model_services_ready、pull_lifecycle
或 pull_runtime；9 项生命周期尚未执行，pull/summary.md 不存在符合该执行阶段。
本轮未启动模型服务，cleanup PASS 不代表占用端口的其他进程已经退出。
报告 Git 为 5a1a94c3c2bf6e7160226a7f61e6fd4559020161，SM70/CUDA12.6。
随后用户回传只读排障结果，目录为
`test/distributed/results/20261129T103132Z_pd_v106_port_diag_9c504e17`：

- 原总退出码为 1；traceback 定位原 run.py 的 prepare 调用 E08 idle，在普通 bind 时失败。
- 原 listeners 中没有 8000、8002、8100、8200 监听；原 GPU jobs 为空，
  cleanup 的 pids、forced、remaining 均为空，stderr 为空。
- 当前四个测试端口的监听、全部 TCP 状态以及 GPU jobs 查询均退出 0 且无匹配记录。
- V105 总退出码 0；其 test/supervisor PID 22127/22126，以及 V106 的
  22590/22589 均已不存在或不可读。诊断未启动模型、发送请求或终止进程。

原辅助逻辑依次对四端口做普通 socket.bind 检查，未设置 SO_REUSEADDR。
原报告没有失败端口编号，也缺当时全部 TCP 状态；短暂占用或 TIME_WAIT 仅为可能，
不能由当前空闲反推历史原因，不判定为模型、KV 或 Eager 实现错误。
随后提供的新目录续验命令保留原 runner 字节与摘要，公共锁防重，后台最多等待端口可绑定
120 秒，再执行原完整 preflight；超时保留证据并非零退出，不停止任何其他进程。
仍执行既定 9 项生命周期与 5 项编排，原失败和退出码不变；代理仅检查命令语法及
模拟端口等待路径，未编译、未提交服务器任务。
后续 V107 旧启动命令要求唯一 V106 原目录通过；用户执行后在来源核查阶段退出，
该次未启动 V107 测试。随后提供引用续验目录并核查报告、退出码及运行/卸载证据的更正命令，
用户随后已明确确认 V107 总报告 PASS，验收范围见其条目；原失败不覆盖。V108 后续续验也已由用户确认成功，历史启动失败保留；V109 随后也已由用户确认成功，范围见其条目。

</details>

<a id="pd-v107"></a>

<details>
<summary>PD-V107｜第 8 步普通 TP2→TP1、P Prefix 开启/D Eager push 生命周期</summary>

既定配置为 P=GPU1/2 TP2 Eager/Prefix 开启、D=GPU0 TP1 Eager/Prefix 关闭、
回传关闭；FP16、页长 128、预算 2048 Token、固定 257 Token Prompt。
9 项生命周期为缓存预热、old_boot、expired、announce_only、source_ready、
target_ready、transfer_ready、client_disconnect、取消后缓存复用；另有 5 项编排。
验证 P 双 rank 缓存命中/保留、NCCL、源分片配对、P 推送、D 实际 Eager、活动占用
释放及正常卸载；不含生成准确性、并发/在途取消或性能验收。

2026-11-29 用户在更正命令后明确回传“第8步 PD-V107 TP2→TP1 P Prefix/D Eager push
生命周期: PASS”，按上述既定 9 项生命周期与运行/清理范围验收成功，依据为用户确认，
非代理实跑。本次仅有 PASS 标题，未贴运行目录、逐项表、总/子组退出码、runtime、
shutdown 或清理日志原文；不编造实测次数、退出码或 PID 数量。V106/V107 两方向
共 18 项完成，本机 V72～V107 累计 332 项，编排及 E09 独立补验不重复计入。
完成不重跑；不扩大为第 7 步生成准确性、第 8 步全量或性能验收通过。

以下为原来源核查退出及更正命令的历史记录：
2026-11-29 用户执行此前 V107 命令，终端异常明确指向 V106 原失败目录
`test/distributed/results/20261129T101857Z_pd_v106_tp2_tp1_prefix_eager_pull_fd5f6dc6`
“尚未完整通过”。旧 glob 未匹配包含 retry 的续验目录。此次在来源核查阶段退出，
发生于新目录创建和后台提交之前，未运行 V107 用例，不能记作生命周期失败，
也不影响用户已经确认的 V106 续验成功范围。

更正命令只选择唯一 V106 retry 目录，验证其 retry_of、总 5 项/子组 9 项报告与退出码、
正常卸载、缓存/NCCL/Eager 证据及原 runner 摘要。生成的 V107 测试逻辑与此前命令相同；
复用已审查的端口等待监护逻辑并修正标题和来源，后台最多等待 120 秒后仍执行完整
preflight。已有目录及公共锁防重复，原失败不改。命令已完成 AST、Bash 语法检查及
模拟来源选择/拒绝路径核查；代理未编译、未运行模型或提交服务器任务，验收依据为上述用户服务器确认。

</details>

<a id="pd-v108"></a>

<details>
<summary>PD-V108｜第 8 步普通 TP1→DP2×TP1、P Prefix 开启/D Graph pull 生命周期</summary>

既定配置为 P=GPU0 TP1 Eager/Prefix 开启，D=GPU1/2 两个独立 TP1 Graph 副本、
load、Prefix 关闭，回传关闭；FP16、页长 128、预算 2048 Token、固定 257 Token Prompt。
15 项生命周期包括 old_boot、expired、announce_only 三项服务级检查，以及缓存预热、
source_ready、target_ready、transfer_ready、client_disconnect、取消后缓存复用
六种场景各两次覆盖双目标。另有 5 项编排，核查 P 缓存命中/保留、双目标 Graph、
隔离、D 拉取、活动占用释放及正常卸载；不含生成准确性、并发/在途取消或性能。

2026-11-29 用户在新目录续验命令后明确回传“第8步 PD-V108 TP1→DP2×TP1 P Prefix
pull 生命周期: PASS”，按上述既定 15 项及运行/清理范围验收成功，依据为用户确认，
非代理实跑。本次仅有 PASS 标题，未贴续验目录、逐项表、总/子组退出码、runtime、
shutdown 或清理日志原文；不编造实测次数、退出码或 PID 数量。本机 V72～V108
累计 347 项，编排与 E09 独立补验不重复计入。完成不重跑，不扩大为第 8 步全量验收。

以下为首次启动失败及编排修正的历史记录：
2026-11-29 用户首次回传目录
`test/distributed/results/20261129T105945Z_pd_v108_tp1_dp2_prefix_pull_c7718fdd`：
总退出码 1；总报告 FAIL，仅 2/5 编排，preflight 为 `OSError: [Errno 98] Address already in use`、
process_cleanup PASS。模型服务就绪及 15 项生命周期未执行，pull/summary.md 不存在；
stderr 未显示内容。报告 Git 为 5a1a94c3c2bf6e7160226a7f61e6fd4559020161，CUDA12.6/SM70。
本次尚无 preflight.traceback、原始 TCP/监听快照或 cleanup.json 原文；不能确定具体
失败端口、真实监听者或 TIME_WAIT，不能把 V106 旧诊断直接当作 V108 的现场证据。

核对此前交付命令确认：V108/V109 旧监护程序直接启动 runner，没有端口等待；
V106/V107 后补的等待未同步到这两条已交付命令，是编排交付遗漏。原辅助函数对四个
固定端口立即普通 bind、遇到冲突便退出；它未提供具体失败端口，难以区分暂态与监听。
随后交付的 V108 独立 retry 目录命令保持 runner 字节/摘要与 15 项用例不变，先验证原
失败范围/清理和前项 V107 归档，公共锁与已有目录防重。后台记录四端口的 TCP 状态、
监听详情、绑定异常端口及查询命令/退出码；有监听则非零停止启动，无监听但绑定
冲突则限时等待，允许启动时仍执行原完整 preflight。不开启端口复用、不终止其他进程，
历史失败不覆盖。V109 命令同步改为只读取通过的 V108 retry 目录，并复用相同启动保护。
更正命令已完成 Python AST/Bash 语法检查及监听、暂态、超时、权限错误、查询失败的
模拟检查；代理未编译、未执行模型或 GPU 测试，V108 验收依据为上述用户服务器确认。
V109 同配置 push 的 15 项随后也已由用户明确确认通过，V108/V109 两方向共 30 项完成，不重跑。

</details>

<a id="pd-v109"></a>

<details>
<summary>PD-V109｜第 8 步普通 TP1→DP2×TP1、P Prefix 开启/D Graph push 生命周期</summary>

既定配置与 V108 相同，方向改为 push：P=GPU0 TP1 Eager/Prefix 开启，D=GPU1/2
两个独立 TP1 Graph 副本、load、Prefix 关闭，回传关闭；FP16、页长 128、预算 2048
Token、固定 257 Token Prompt。15 项为三项服务级拒绝/取消检查，以及缓存预热、
source_ready、target_ready、transfer_ready、client_disconnect、取消后缓存复用
六种场景各覆盖两个目标；另有 5 项编排。核查 P 缓存命中/保留、P 推送、双目标
Graph/隔离、活动占用释放及正常卸载；不含生成准确性、并发/在途取消或性能。

2026-11-29 用户在完整更新版命令后明确回传“第8步 PD-V109 TP1→DP2×TP1 P Prefix
push 生命周期: PASS”，按上述既定 15 项生命周期与运行/清理范围验收成功，依据为
用户确认，非代理实跑。本次仅有 PASS 标题，未贴运行目录、逐项表、总/子组退出码、
runtime、shutdown 或清理日志原文；不编造实测次数、退出码或 PID 数量。
V108/V109 两方向共 30 项完成，本机 V72～V109 累计 362 项；编排与 E09 独立补验
不重复计入。本批已交付用例完成不重跑，不扩大为第 8 步整体或性能验收通过。

以下为原来源核查退出及更正命令的历史记录：
2026-11-29 用户再次贴出旧 V109 启动命令及异常：来源 glob 不含 retry，选中
`test/distributed/results/20261129T105945Z_pd_v108_tp1_dp2_prefix_pull_c7718fdd`，
在 passed 来源检查时报告“尚未完整通过”。异常发生在新目录创建和后台提交之前，
该次未启动 V109，不计作生命周期失败，不影响 V108 已确认的续验成功范围。
重新提供完整更新版，并增加开头版本提示；测试逻辑和验收范围不变。

原启动命令的 V108 来源选择和端口等待均已更正：只选择唯一 V108 retry 目录，
验证原失败来源标识、总 5 项/子组 15 项报告及退出码、运行计数、双目标覆盖、
正常卸载与代码摘要。继承已审查的端口监护程序：记录 TCP 状态，有监听则非零退出，
无监听但绑定冲突则限时等待，之后仍执行完整 preflight。公共锁、阶段锁与已有目录
防重复，旧报告保持不变。完整命令已交付并完成语法及模拟来源检查；代理未编译、
未运行模型或提交服务器任务，验收依据为上述用户服务器确认。

</details>

<a id="pd-e09"></a>

<details>
<summary>PD-E09｜第 8 步 SIGTERM 正常卸载修正与单请求补验</summary>

V82/V83 的 22 项生命周期及两个 runtime 均通过，唯一收尾 FAIL 为 D 缺正常卸载记录。
用户回传总退出码 1、P/D 均 143、D 原生日志为空且没有 shutdown.json；旧报告原样保留。
根因是正式服务用 SystemExit 传播 SIGTERM，普通 TP 模型上下文因此走异常回收。
已做最小 Python 入口修正：仅当服务排空事件已置位且退出码为 128+SIGTERM 时，延后
传播该退出异常，让 ExitStack 正常关闭模型；随后仍以 143 退出。未排空、启动异常、
其他退出异常或正常卸载本身失败均不转成成功。C++/CUDA 计算、协议、KV、Graph
及全局 TP 会话实现不变；Python 的职责是服务启动/退出适配。

服务器命令先校验旧任务唯一失败、总/子组退出码、coverage、清理和脚本摘要，再做
实时 GPU/端口/任务检查。仅对已知摘要的 PD cli.py 应用同一修正，备份前后源码与差异，
原子替换并记录新摘要；若存在其他改动则停止，已应用时不重复修改。无需 Git 同步或编译。
原摘要 3224368250f30b8c9b4e8dd332c1963243cd640758df2434e52d782d3b78ec6a，
新摘要 1e25e7f0f32582bae53c501dc1dbafe943e20815d755e883f1607de3806c7be9。

独立补验范围 4 项：preflight、model_services_ready、graph_request、process_cleanup。
复用 P=GPU1/2 Attention DP2/EP2 Eager、D=GPU0 TP1 Graph，Prefix/回传关闭，
只发一次正式 pull 非流式请求，固定 Prompt/种子、禁用 EOS、输出 8 Token；核对实际
Token ID 完整性、唯一 P/D 配对、Prefill/传输完成、请求释放、D Graph 捕获 1/回放 8、
无 Eager 回退和正确传输方向。随后发送 SIGTERM，要求 P EP 与 D Graph 的原生正常
卸载记录和资源归零，同时外层 P/D 服务退出码仍为 143，所有本轮进程退出。
这是正常卸载补验，不是三级生成准确性比较、并发取消或性能验收；不重跑原 22 项。

命令后台运行，独立目录留存完整命令、PID、日志、退出码、JSON/CSV/Markdown/XLSX。
已完成代码 Review、Python AST、Bash 语法、生成脚本差异和服务修正字节一致性核查；
本地未编译、未运行模型或 GPU；以上为首次补验命令交付时记录。V82/V83 原报告的总 FAIL 始终保留，补验另记。

**首次补验回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T053634Z_pd_e09_shutdown_4772ecee`。
总报告 FAIL，已执行 2/4 项：preflight 因 `Git与E08准备报告不一致` 失败，
process_cleanup PASS，但 pids/forced/remaining 均为空；模型服务及 graph_request
均未执行，request_check.json、d.shutdown.json 缺失是尚未执行的结果，不是新的卸载失败。
用户本次未单独贴出总退出码，不编造该文件内容。报告 Git 为
`5a1a94c3c2bf6e7160226a7f61e6fd4559020161`，此前服务器已合并远端 sk；
代理提供的补验命令仍锁定 E08 的 `7c06b854...`，未适配这次已授权代码同步。

**同范围续验命令**：复用该次已归档 runner，验证固定摘要、仅上述启动失败、
原退出码与空清理记录后，新建 `pd_e09_shutdown_retry` 目录；保留原 FAIL 和所有归档。
不再要求新旧 Git 提交号相等，改核对：当前已提交代码与已审查的 sk 提交
`cc678e5cc159b877377f4707a055601f61395133` 在非 Markdown 文件上相同；
相对 E08，除已知 Python 入口修正、测试/项目记录外的非文档文件无变化；无未提交
代码差异；磁盘上 PD 入口摘要为已知修复版本。差异/提交号/摘要保存至 revision_check.json。
仍核查 V66 四个产物的原摘要及动态库、GPU/端口/已有任务空闲，复用两把锁防重复。
新旧 Git 不同本身不再阻断；未知源码变化仍停止，不能仅改写旧报告 Git 或删除版本门槛。

本轮仍仅 4 项、1 次正式 pull 生成 8 Token 后验证实际 D Graph 与 P/D 正常卸载，
不重跑旧 22 项。使用已同步修复，命令不更新 Git、不编译、不改写功能源码或 .sh；
后台 PID/命令/日志/退出码及四格式报告要求保持。命令 Review、外层和生成脚本 AST、
Bash 语法、函数差异与本地 Git/修复摘要只读核查已通过；本地未编译或运行模型，
以上为续验命令交付时记录，后续用户服务器结果如下。

**续验回传（2026-11-29）**：目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T054318Z_pd_e09_shutdown_retry_fa1d8d0b`。
用户回传总报告 PASS、4/4 全部 PASS：preflight、model_services_ready、graph_request、
process_cleanup。实际 Git 为 `5a1a94c3c2bf6e7160226a7f61e6fd4559020161`，
已审查代码对应 `cc678e5c...`，Python 入口修复摘要与预期一致，CUDA12.6/SM70。

单次正式 pull 生成 8 Token；D Graph captures=1、replays=8、warmups=1、
eager_decodes=0。D 拉取 24 批、786432 字节，P 两项传输计数均为 0。P 源副本 0
（GPU1）到 D 副本 0（GPU0），连续到分页 KV；双端 request/transfer/pair 一致、
released=true、error 为空，P prefill_done=true、D completed=true。pull 的
P completed=false 符合本方向的记录语义，不追加为失败。准确性明确 NOT_EVALUATED。

cleanup 记录 8 个 PID，forced=[]、remaining=[]。D 原生正常卸载原文已回传：
status=PASS、event=shutdown、shutdown_complete=true；KV active=false、容量/Token/
设备字节均为 0，Graph active=false、工作区及捕获/回放/warmup/Eager 计数归零，
前缀设备/池字节及页计数为 0。allreduce 工作区仍记 388 字节，不将其混写为所有
设备工作区归零；这不属于约定的 KV/Graph 清零范围，本轮进程最终均已退出。

process_cleanup 的既定检查还覆盖 P EP 正常卸载与两端外层退出码 143；
本次未单独贴出 P 卸载、P/D 退出码、总退出码或 stderr 原文，不声称直接读取这些文件。
按完整 PASS 报告与已贴实际执行/卸载证据，E09 约定范围验收成功，来源为用户服务器
回传；V82/V83 以原 22 项生命周期及本次共同收尾补验组合验收成功，原两次 FAIL
归档保持原样，不重跑原用例。本次只更新 TODO，未修改功能代码或启动新任务。

</details>

<a id="pd-e10"></a>

<details>
<summary>PD-E10｜主动断连后的 HTTP 日志处理</summary>

V82/V83 用户回传 D stderr 四次取消异常后，错误响应写入已关闭连接触发 BrokenPipe。
四条断连用例均收到实际输出、无重试、请求/Graph/KV 释放 PASS；日志与这些主动断连
场景一致，不据此否定已通过的资源检查。后续单独核对预期断连是否应简化日志，以及
如何保留真正的计算或资源管理错误。本轮不修改 HTTP Handler，不与 E09 停机修正混合。

</details>

<a id="pd-v66"></a>

<details>
<summary>PD-V66｜第 1 步新服务器四个原生目标编译（2026-11-29）</summary>

PD-E07 已回传，默认 CUDA 13 不适用于本机 SM70；先核对本地 CUDA 12 完整工具链与
NCCL/开发头文件，再按现场 GPU 架构及 CUDA/GCC/Python/NCCL 选择配置，在新构建目录
构建 fastllm_pd_core、fastllm_tp_generate、fastllm_moe_generate、fastllm_tp_worker。
保存源码提交、配置命令、日志、退出码与产物摘要；不直接复用旧 CMakeCache。
四个目标成功仅验收编译，实际加载、控制回归、真实 GPU IPC 与模型运行独立验证。
**工具链补查回传（2026-11-29）**：退出码 0，所有查询为 0；本次未贴运行目录，不编造目录。
`/usr/local/cuda-12.6/bin/nvcc` 为 12.6.85，架构清单包含 sm_70；CUDA 13 清单无 sm_70。
G++ 13.3，Python 3.12 开发头文件存在；NCCL 系统库与开发包为 2.28.3-1+cuda12.9，
`/usr/include/nccl.h` 版本对应，libnuma-dev 已安装。third_party 下 pybind11 头文件缺失。
NCCL 发行说明列明支持 CUDA 12.x/13.x，实际本机通信能力仍须运行验证：
[NVIDIA NCCL 2.28.3](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2283/release-notes/rel_2-28-3.html)。

**服务器命令已准备**：阶段锁与公共 PD 锁、防重复目录检查；独立会话后台启动，记录 PID、
完整命令、各步骤命令、stdout/stderr、退出码、summary.md/JSON 与四个产物 SHA256。
在本轮结果目录下载并校验 PyPI 的 pybind11 2.13.6 wheel，解包至 deps，通过本轮
PYTHONPATH 提供头文件；不写 third_party，不更改 venv 中现有包。优先 aria2c，缺失时明确
说明后使用 Python 下载；不通过 pip 从网络重新下载。固定 CUDA 12.6、SM70、G++ 和服务
Python；构建位于本次结果目录的 build 子目录，CUDA runtime/cuBLAS 显式指向 12.6。
CCCL 若旧目录是固定提交的完整干净 checkout 则复用，否则走既有 CMake 固定依赖流程。
系统 NCCL 保持现状；不更新主仓库或切换分支，不启动模型或旧测试。构建通过不能代替加载、
协议及真实 IPC；服务依赖 transformers/tokenizers/numpy/openpyxl 仍需随后准备。
本地完成命令 Review、双层 Python AST 与 Bash 语法检查，未下载 wheel、未编译或运行 GPU；
以上为命令交付时的准备记录，后续服务器结果见下。

**首次 warning 回传时的历史记录**：worker 编译出现 `-Wunused-result`，对应日志写入
未检查 write 返回值；当时尚缺运行目录、退出码及汇总，因此先只读查询已有构建。
没有重复启动，也未为该提示修改功能代码。

**最终验收依据（用户服务器回传，2026-11-29）**：
`test/distributed/results/20261129T014248Z_pd_v66_build_6dfa8814`，退出码 0，
`summary.md` 为 `PD-V66 编译：PASS`，阶段 `artifacts`；stdout 最后显示
`[100%] Built target fastllm_tp_worker` 及 `PD-V66 PASS exit_code=0`。
原构建监护进程已退出，与上述完成结果一致，不是仍在等待的任务。

四个原生目标编译与产物存在性的约定范围验收成功；产物位于上述目录的 `build/`。
stderr 保留未检查 write 返回值、枚举位运算弃用及部分虚函数覆盖警告，未导致本轮构建失败；
不据此修改或清理第三方代码。尚未回传 summary.json 中的产物摘要值，不补写具体 SHA256。
本轮没有执行原生加载、模型、协议或 GPU IPC 验收。后续明确指定此 build 的产物，
避免误加载旧 build-process-tp；补齐相应 Python 运行依赖后再分别验证。
旧服务器已通过范围和第 7 步暂停状态保持，本地仅记录用户证据，未代编译或代跑。

</details>

<a id="pd-v67"></a>

<details>
<summary>PD-V67｜新服务器 V66 原生 PD 扩展加载</summary>

2026-11-29 用户要求“执行下一步”。命令复用 V66 已成功的独立构建目录，先核对其
退出码、汇总和四个产物摘要；在实际 protocol 子进程中调用正式 `_core.load()`，
核对扩展路径/摘要、C++ 实现、ABI=1、CUDA 编译标记及进程映射的 CUDA12 Runtime。
包内旧扩展优先于环境变量时直接拒绝，不通过修改模块加载逻辑绕过。记录 native_load.json；
仅验收 PD 扩展加载，不替代另外三个模型执行器、NCCL 集合通信或真实 GPU 运行。

**验收来源（2026-11-29 用户服务器回传）**：总报告为“PD 新产物加载与协议：PASS”，
其中 native_load 为 PASS，明确记录新扩展路径、摘要、ABI、CUDA12 Runtime 已核对。
按本项加载范围验收成功；本次粘贴未包含运行目录、独立退出码文件及具体摘要值，
这些字段待后续归档，不编造或要求重跑已通过检查。

</details>

<a id="pd-v68"></a>

<details>
<summary>PD-V68｜新服务器 protocol 控制与映射回归</summary>

同一实际测试进程通过 V67 后，执行现有 check_protocol 正式入口的 41 个独立 case，
覆盖控制、映射与模拟完成事件；不加载模型、不做 GPU 数据搬运、不运行生成或 numeric。
本轮核对发现依赖均为 Python 标准库，XLSX 由仓库自带 writer 生成，无需先安装
transformers/tokenizers/numpy/openpyxl；这些包的后续模型/工具需求仍单独处理。
通过标准为子进程退出码 0、41 个唯一用例全部 PASS、报告中的原生路径与摘要等于 V66，
Markdown/CSV/JSON/XLSX 齐全。总流程保存阶段报告；V67 与本组独立列项，合计 42 项，
不把 protocol 汇总行当成一个原始 case。
命令使用启动锁/公共 PD 锁、已有阶段目录防重复、独立会话后台运行；15 分钟超时后仅终止
本轮测试进程组，保留 FAIL、PID、命令、日志和非零退出码。源码与依赖不改动，不新增 .sh。
命令交付时，本地仅完成代码 Review、双层 Python AST/Bash 语法检查，未执行原生/GPU 测试。
后续安排 GPU0/1/2 间实际 IPC，GPU3 不参与跨卡 PD；第 7 步保持暂停。

**验收来源（2026-11-29 用户服务器回传）**：总报告 protocol 为 PASS、41/41，独立
protocol 报告为 PASS 并展示全部 41 个用例：映射 12 项、路由策略 8 项、MoE 配置 6 项、
取消/完成/健康/历史/重试/容量/元数据与拒绝等 15 项均通过。控制与映射约定范围验收成功；
总报告保留“未运行真实 GPU IPC 或模型生成”的范围。具体运行目录与退出码文件本次未贴，
不补写未经回传的数值；可随下一轮归档补齐，无需重复执行此轮。

</details>

<a id="pd-v69"></a>

<details>
<summary>PD-V69｜第 4 步新服务器 GPU0/1 真实 IPC</summary>

2026-11-29 本轮范围：GPU0 与 GPU1，既有 IPC 入口的 24 个用例（12 个 pull/push
逻辑分片与布局搬运、12 个拒绝/取消场景），核对实际 GPU 内容、保护字节、迟到通知与释放。
逻辑 TP4 复用两张物理卡，不代表四卡模型部署；GPU0/2、GPU1/2 后续分别执行，GPU3 不参与。
本项属于原计划第 4 步，不替代第 8 步实际服务生命周期；第 7 步仍暂停。

通过标准：24 个唯一用例全部 PASS、测试与总退出码均为 0、GPU 所有者进程退出、
Markdown/CSV/JSON/XLSX 报告完整。复用 V66 独立构建的原生扩展并核对实际路径与摘要；
对测试分配夹具使用已有 library 参数明确选择 CUDA12.6，避免默认库查找选择 CUDA13。
仅在本次结果目录内生成 Python 编排文件，spawn 所有者进程沿用相同运行库选择；
C++ 调度/传输/释放、CUDA stream/同步及内容比较均复用现有实现，不修改仓库源码或 .sh。
启动锁、公共 PD 锁与已有阶段目录防止重复提交，GPU0/1 UUID 与占用检查不通过时停止；
后台记录完整命令、PID、环境、源码/产物摘要、日志和退出码，超时仅清理本轮进程组。
本地已完成命令 Review、Python AST 与 Bash 语法检查；未编译、未连接服务器或代跑 GPU。


**验收来源（2026-11-29 用户服务器回传）**：总报告“第4步 PD-V69 GPU0/1 IPC：PASS”，
列出全部 24/24 用例 PASS，包括 12 个传输组合与 12 个拒绝/取消场景。按本项范围验收成功。
本次未贴运行目录及独立退出码文件，留待归档，不编造数值或因此重跑；不扩展为其他卡对、
模型部署、性能或第 8 步服务验收。本地仅更新记录，未代跑。

</details>

<a id="pd-v70"></a>

<details>
<summary>PD-V70｜第 4 步新服务器 GPU0/2 真实 IPC</summary>

2026-11-29 本轮范围：复用 V66 原生产物与 CUDA12.6，在 GPU0/2 独立执行既有 24 个 IPC
用例，覆盖 pull/push 实际内容、布局、拒绝、取消和释放。通过标准沿用 V69；先核对已有
任务与本机 UUID/占用，不重复 GPU0/1。本项不扩大为模型或性能验收。

用户确认换机后的 P2P 记录后要求执行下一步，已准备完整服务器后台命令。命令核对 V69
总退出码 0、24/24 PASS、已交付编排的 SHA256 与测试依赖摘要，再将其复制到本轮独立
结果目录，仅调整验收编号、物理 GPU UUID/索引与说明文字。GPU0/2 通过 UUID 暴露给进程，
进程内逻辑编号仍为 0/1；正式 IPC 用例、传输后端、CUDA12.6、超时清理及报告流程不变。
保留阶段锁、公共 PD 锁和已有目录防重复；原 V69 目录不修改，不新增 .sh 或更新 Git。
本地完成编排差异 Review、双层 Python AST 和 Bash 语法检查，未编译、未代跑服务器测试。

**验收来源（2026-11-29 用户服务器回传）**：总报告“第4步 PD-V70 GPU0/2 IPC：PASS”，
完整列出 24/24 用例全部 PASS（12 个传输组合、12 个拒绝/取消场景）。按本项约定范围
验收成功，不重跑。运行目录与独立退出码文件本次未贴，留待归档，不编造数值；本地仅
记录用户证据，不扩展为 GPU1/2、模型、性能或第 8 步验收。

</details>

<a id="pd-v71"></a>

<details>
<summary>PD-V71｜第 4 步新服务器 GPU1/2 真实 IPC</summary>

2026-11-29 本轮范围：GPU1/2 独立执行同样 24 个 IPC 用例，通过标准沿用 V69；
在 V70 结束且资源释放后执行。两组各自保存报告，不合并为超过 50 个 case 的脚本。
GPU3 不参加本轮 P2P 传输验证，第 7 步继续暂停。

V70 回传通过后，已准备复用其后台编排的完整命令：先核对 V70 总退出码 0、24/24 PASS、
编排 SHA256 与测试依赖摘要，再复制到 V71 独立结果目录，仅调整编号及物理 GPU1/2
的 UUID、索引和说明。进程内逻辑设备仍为 0/1，复用 V66 产物、CUDA12.6、24 个用例、
超时清理及四种格式报告；阶段锁、公共锁与已有目录防止重复启动。原报告与源码不改，
不新增 .sh、不更新 Git。本地仅完成差异 Review、AST 与 Bash 语法检查，未编译或代跑。

**验收来源（2026-11-29 用户服务器回传）**：运行目录
`/home/project/vllm_fastllm/test/distributed/results/20261129T024756Z_pd_v71_ipc_gpu12_963e46c6`。
用户同时展示总 `exit_code=0`、总报告“第4步 PD-V71 GPU1/2 IPC：PASS”，完整列出
24/24 用例 PASS（12 个传输组合、12 个拒绝/取消场景）；所拼接的 stderr.log 没有输出。
按本项约定范围验收成功，本轮三组卡对合计 72/72 PASS，不重跑。未单独贴出的 ipc 子目录
退出码与报告字段不另行编造；具体 PID、源码/产物摘要以该目录原始归档为准。
通过范围为实际跨进程 GPU 内容、拒绝、取消和释放，不扩展为真实 TP4 模型部署、
NCCL 集合通信、模型生成、性能或第 8 步实际服务验收。本地仅记录用户证据，未代跑。

</details>

<a id="pd-v41"></a>

<details>
<summary>PD-V41｜第 1 步新环境：四个原生目标编译（2026-11-28）</summary>

**验收范围与依据**：服务器重装后，用户回传“四个目标编译完成”，并展示
`build-process-tp/` 中 `_pd_core.so`、`fastllm_moe_generate`、
`fastllm_tp_generate`、`fastllm_tp_worker` 四个产物及最终 worker 构建成功输出。
本项只验收这四个目标编译成功；运行时加载、协议回归、真实 GPU 传输与模型生成
分别验证，不由编译结果推定通过。当前状态与下一步见主表。

**用户提供的环境**：服务器 C.62948395，4×V100-SXM2-32GB，CUDA Toolkit 12.6、
GCC 13.3.0、Python 3.12.16；实际加载路径及产物摘要待后续报告补充。
2026-11-28 用户回传环境检查目录
`/home/project/vllm_fastllm/test/distributed/results/20261128T025827Z_pd_environment_9bc59d89`，
检查时服务器 Git 为 `2b682f8fd89200a675caf64dafa90599fe839201`（不据此倒推编译时提交）。
四卡两两 NV2，P2P 读写矩阵均为 OK，均属 NUMA 0；每卡空闲 32495 MiB。
模型目录为 `/home/models/Qwen1.5-MoE-A2.7B-Chat`，服务端口检查无监听。
GPU UUID 已与旧环境不同，后续按新环境分配卡；异构 TP 的旧拓扑阻塞已解除，
可安排真实 TP1→TP2、TP2→TP1，但这些组合仍须独立验收，六卡组合仍受卡数限制。
2026-11-27 各项验收记录及原始证据保持原样；本地只更新记录，未编译或代跑测试。

</details>

<a id="pd-v42"></a>

<details>
<summary>PD-V42｜第 2 步新环境：协议与逻辑映射（2026-11-28）</summary>

**验收来源与范围**：用户执行新环境的 protocol 命令并查看结果后，明确回复
“全部pass”。按该脚本约定的 41 个控制与逻辑映射用例记录验收，覆盖原生 C++
核心调用、协议、分片映射、路由基本逻辑与模拟传输完成；不扩展为真实 GPU
传输、模型生成或 Attention DP/EP 验收。详细结果目录、退出码数值、服务器
Git 提交及实际加载扩展的路径和摘要未回传，不补写推测数据。本地未编译或代跑。

后续安排：继续原第 7 步尚未完成的 Attention DP/EP 组合；新拓扑与模型目录已核对。
副本证据修正已通过控制回归（PD-V43），随后在 GPU 0、1 建立 Attention DP2/EP2、Eager、Prefix 关闭的
非 PD 基线。已有前缀一致性问题保留为独立待办。
当前验收状态及下一步统一见主表；不重置此前普通 TP/DP 矩阵的验收结论。

</details>

<a id="pd-v43"></a>

<details>
<summary>PD-V43｜第 7 步准备：Attention 副本证据与基线配置回归</summary>

**发现与范围（2026-11-28，静态检查）**：Attention 单副本的 `cache` 命令返回
一个 rank 的状态，而其 `ready` 引用整个 EP 组，旧 evidence 因此返回全部 worker；
基线检查要求 worker 与状态数量相等，会在录制前失败。这是证据对应关系问题，
尚无本项服务器失败日志，不表述为已观察到模型计算失败。

**实现边界**：C++ 服务证据接口选择本副本的 worker、校验 rank/device 对应关系，
另存完整 EP 组与并行配置；不修改共享 ready、组内执行顺序、算子或调度。
Python 基线适配将 EP 配置纳入归档比对，普通 TP/DP 的配置格式保持兼容。

**通过标准**：`launch.py evidence` 的 9 个正式 C++ 接口控制用例全部 PASS、退出码 0，
验证普通 TP1/TP2、Attention EP2 两个 rank、EP4 末 rank、错误 rank/device 拒绝、
共享组信息不被修改及归档区分 EP 规模。原生状态为注入数据，不替代 GPU 或模型验收。
本地仅静态 Review、Python AST 与差异检查，未编译或运行 C++ 用例。
随后再进行 Attention DP2/EP2 的正式服务基线录制；当前状态统一见主表。

**验收来源（用户回传，2026-11-28）**：运行目录
`/home/project/vllm_fastllm/test/distributed/results/20261128T031357Z_pd_evidence_316ec485`，
退出码 0，9/9 用例 PASS，stderr 为空。普通 TP1/TP2 的 worker 与状态数量分别为
1/1、2/2；Attention EP2 两个 rank 与 EP4 末 rank 的单副本均为 1/1。
三项错误 rank/device 检查均拒绝，原生命令提交数为 0；归档正确区分普通 TP2、
Attention TP1 以及 EP 组规模。结论来自服务器回传，本地未编译、未代跑。
本次只验收副本证据与基线配置，不代表 EP4 真实部署、模型生成或 GPU 传输通过。

</details>

<a id="pd-v44"></a>

<details>
<summary>PD-V44｜第 7 步准备：Attention DP2/EP2、Eager、Prefix 关闭的非 PD 基线</summary>

**首次失败证据（历史，用户回传，2026-11-28）**：运行目录
`/home/project/vllm_fastllm/test/distributed/results/20261128T032342Z_pd_ep2_reference_c30464f5`，
退出码 1，`attention_ep2_reference_runtime` 报
`ModuleNotFoundError: No module named 'transformers'`。
错误发生在编排脚本导入 Tokenizer 阶段，尚未启动本次模型服务或执行 15 个基线用例；
不据此判断 Attention DP/EP 模型计算错误。保留原失败目录，补齐服务器 Python 依赖后
在独立新目录重跑同一范围。本地未编译、未执行服务器测试。

**验收证据（用户回传，2026-11-28）**：生成录制目录
`/home/project/vllm_fastllm/test/distributed/results/20261128T033907Z_pd_generation_536f636f`，
15/15 用例 PASS、退出码 0；总流程 `attention_ep2_reference_runtime` PASS、退出码 0。
`runtime_check.json` 中 rank 0、1 的 `eager_decode_increase` 均为 70、`passed` 均为 true，
`archive_complete=true`、总 `passed=true`。总编排目录未在本次输出中回传，不推测填写。
本次首 Token 与固定种子用例的 Prompt 均为 6 Token；后续复用本次归档输入，
不混用旧环境的 Prompt Token ID 或不同配置基线。
基线文件为上述生成目录的 `reference.json`。结论来自用户服务器结果，本地未代跑。
本项验收限非 PD 录制、双 rank Eager 与归档完整性，不证明 PD exact、回传、
前缀一致性或完整批次不变性已通过。当前状态及下一步统一见主表。

**约定范围（2026-11-28）**：新环境物理 GPU 0、1 上启动一个完整推理服务，
Attention DP=2、EP=2、Attention TP=1，内部 `load` 路由，FP16、连续 KV、
Eager、Prefix 关闭。不启用 `batch_invariant` 实验选项；现有 Attention 批次不变性
和前缀问题保持独立记录。本轮先保存同配置输出，不以基线录制证明这些问题已解决。

**通过标准**：正式完整服务经 Router 录制 15 个用例、21 个请求，全部 PASS、
退出码 0；每个 Attention rank 的单 worker、状态和共享 EP 组证据对应，
两个 rank 均有 Eager Decode 增量，Graph/Prefix 保持关闭；基线包含全部请求、
摘要一致，服务身份与配置在录制前后保持一致。另有 1 个运行核查对象，生成
Markdown、CSV、JSON、XLSX，保存启动命令、PID、配置、日志及退出码。

**实现边界**：复用 C++ 服务调度与 EP 组轮次协调、CUDA 模型计算；Python 仅负责
CLI/HTTP/Tokenizer、后台编排、归档与核查。不新增算子、不改变模型执行流程。
本地仅核对接口、Review 服务器命令及静态语法检查，未编译、未代跑 GPU。
该基线不替代 P→D 交接、PD exact 或不同并发配置之间的批次不变性验收。

</details>

<a id="pd-v45"></a>

<details>
<summary>PD-V45｜第 7 步：Attention DP2/EP2→Attention DP2/EP2 pull、Eager、Prefix 关闭</summary>

**服务器验收证据（2026-11-28，用户回传）**：生成报告 15/15 exact PASS，覆盖首 Token、
流式/非流式、固定种子、并发 2/4 及三轮完整历史请求；生成与总流程退出码均为 0，
`attention_ep2_pull_runtime` 核查 PASS。两端两个副本的本轮请求数均为 [11,10]；
P 的 Eager Decode 增量为 [0,0]，D 为 [81,80]；D 实际拉取增加 504 批、
1271660544 字节。按回传核查报告，配对、双副本执行及请求占用解除均通过。

- 总流程目录：`test/distributed/results/20261128T035344Z_pd_ep2_pull_49ec81cb/`。
- 生成目录：`test/distributed/results/20261128T035652Z_pd_generation_2d84d35a/`。
- 离线基线：PD-V44 的 `20261128T033907Z_pd_generation_536f636f/reference.json`。

结论来自用户服务器结果，本地未编译、未代跑 GPU。验收限本项既定 pull 配置；
多轮用例提供完整历史，未启用回传，不代表历史 KV 回传复用已通过。
本结果也不覆盖 push、Attention 前缀一致性、完整批次不变性或性能；下一项同配置
push 可复用当前 P、D 和离线基线。当前状态统一见主表。

**约定范围（2026-11-28）**：P 使用新环境物理 GPU 0、1，D 使用 GPU 2、3；
两端 Attention DP=2、EP=2、Attention TP=1，内部 `load`，FP16、连续 KV，
Graph/Prefix/回传均关闭。停止 PD-V44 的完整服务以释放显存，保留其离线基线：
`/home/project/vllm_fastllm/test/distributed/results/20261128T033907Z_pd_generation_536f636f/reference.json`。
沿用该基线保存的 Prompt Token ID，不重录基线、不增加并行矩阵。

**启动与实现边界**：P/D 服务均保留四卡可见以供 CUDA IPC 访问，分别把物理
0、1 和 2、3 排在可见列表前两位；正式 EP 规划仅选前两卡加载模型。
P/D 各自独立 EP 组，复用 C++ 调度、组轮次协调、配对及交接，CUDA 计算/IPC；
Python 仅用于正式 CLI/HTTP 接入、后台编排与证据核查，不改功能执行流程。

**通过标准**：复用 `generation` 的 15 个 exact 用例（21 个请求）；同配置
离线对照全部 PASS、退出码 0。另列 1 个运行核查对象，确认 P/D 两个 Attention
副本均承接请求，pair 与实际 UUID、共享 EP 组成员对应；D 两个 rank 均有 Eager
Decode 增量，Graph/Prefix 关闭；请求无错误、P Prefill 完成且源占用解除，
D 接收完成且生成后占用解除，D 本轮真实拉取的批数及字节数增加。
按角色判断阶段完成，不要求 pull 源端产生目标传输完成事件；不把 D 的
`prefill_done` 当作独立 Prefill 计算验收。核查等待异步清理完成后再判断释放。

**命令交付**：独立目录后台运行，保存启动命令、PID、服务及模型日志、完整
前后证据、最终退出码与 Markdown/CSV/JSON/XLSX；测试结束后保留 P/D 及
pull Router 供后续使用。仅静态语法检查与 Review，未本地编译或执行 GPU；
当前验收状态见主表。本项不替代 push、回传、前缀一致性或性能验收。

</details>

<a id="pd-v46"></a>

<details>
<summary>PD-V46｜第 7 步：Attention DP2/EP2→Attention DP2/EP2 push、Eager、Prefix 关闭</summary>

**服务器验收证据（2026-11-28，用户回传）**：15/15 exact 用例全部 PASS，覆盖首 Token、
流式/非流式、固定种子、并发 2/4 及三轮完整历史请求；生成与总流程退出码均为 0，
`attention_ep2_push_runtime` 核查 PASS。两端两个 Attention 副本的本轮请求数均为
[10,11]；P 的 Eager Decode 增量为 [0,0]，D 为 [80,81]；P 实际推送增加
504 批、1271660544 字节。按回传核查报告，双副本执行、配对、EP 组/服务身份稳定、
交接完成及占用解除均通过。仅切换 8000 Router 为 push，P、D 模型服务未重启。

- 总流程目录：`test/distributed/results/20261128T040931Z_pd_ep2_push_70e211c6/`。
- 生成目录：`test/distributed/results/20261128T040938Z_pd_generation_fcf4980d/`。
- 离线基线：PD-V44 的 `20261128T033907Z_pd_generation_536f636f/reference.json`。

结论来自用户服务器结果，本地未编译、未代跑 GPU。验收限本项既定 push 配置；
多轮用例提供完整历史，未启用回传，不代表历史 KV 回传复用、Attention 前缀一致性、
完整批次不变性或性能已通过。Router 日志中的 Transformers 无 PyTorch/TensorFlow/Flax
提示未导致本轮失败；本轮模型推理由 FT 原生后端执行。当前状态及下一步统一见主表。

**约定范围（2026-11-28）**：复用 PD-V45 的 P=[0,1]、D=[2,3]，两端各自独立
Attention DP2/EP2 组、Attention TP1、内部 `load`，连续 KV、Eager、Prefix/回传关闭。
复用 PD-V44 离线基线 `20261128T033907Z_pd_generation_536f636f/reference.json`
及其中的 Prompt Token ID；只把现有 8000 Router 从 pull 切为 push，不重启模型服务。

**通过标准**：正式生成入口的 15 个 exact 用例全部 PASS、退出码 0；另列 1 个运行核查，
确认两端均有 21 个新请求、两个 Attention 副本均执行，交接编号、请求与配对一致，
配对 UUID 与实际 GPU 对应；EP 组成员和服务启动身份不变。D 两个副本均有 Eager
Decode 增量，P 不执行 Decode，Graph/Prefix 保持关闭；等待本轮交接完成和占用解除，
核对 P 端本轮实际推送批数、字节数增量，不用 D 的 `prefill_done` 判断生成是否通过。

**实现与命令边界**：C++ 负责正式调度、配对、交接及生命周期，CUDA 负责模型计算和
IPC 数据搬运；Python 仅做 CLI/HTTP 适配、后台编排和证据检查。Router 切换前核查
端口监听 PID、进程启动身份、命令与在途请求，不使用不可用的 `pidfd_open`，不停止 P/D。
独立后台目录保存命令、PID、前后证据、生成报告位置、运行核查及最终退出码；报告输出
Markdown/CSV/JSON/XLSX。命令交付前完成 Review 与静态语法检查；服务器结果由用户回传，未本地编译或运行 GPU。
该项不覆盖新 pull 改造方案、Graph/Prefix 开启、回传、多并发批次不变性或性能验收。

</details>

<a id="pd-v47"></a>

<details>
<summary>PD-V47｜第 7 步准备：Attention DP2/EP2、Graph 开启、Prefix 关闭的非 PD 基线</summary>

**验收证据（2026-11-28，用户服务器回传）**：

- 总流程：`test/distributed/results/20261128T050046Z_pd_ep2_graph_reference_84b0cd0d/`，
  `exit_code=0`，`attention_ep2_graph_reference_runtime=PASS`。
- 录制目录：`test/distributed/results/20261128T051751Z_pd_generation_389a6f00/`，
  15/15 录制用例 PASS、生成退出码 0；保存 `reference.json`，后续按同配置进行 PD 对照。
- 两个 EP rank 均有真实 Graph 捕获增量 1、回放增量 140；
  `archive_complete=true`、`p_unchanged=true`、`passed=true`。
- 仅重启 8001 对照 Router 后，登记只剩健康的 `full_ep2_graph`，启动编号与 8300
  一致，原后台流程继续并完成。恢复目录为
  `20261128T051745Z_router_recover_5ebb55da/`，结果查看日志为
  `20261128T051857Z_status_e67b537d.log`，均位于上述总流程目录内。
- 本项只验收非 PD Graph 基线、双 rank 执行及归档；不代表 PD Graph exact 对照，
  也不代表 Router 更名清理缺陷已修复，PD-34 保留待修复。结果来自用户服务器，
  本地未编译或复跑模型。

**首次执行记录（2026-11-28，用户回传）**：
`test/distributed/results/20261128T042213Z_pd_ep2_graph_reference_977b8adb/`
的总退出码为 1，运行核查报 `D GPU 映射不是物理 2、3；未停止服务`。
失败位于停止服务之前，尚未录制基线。原因是交付命令直接比较
`CUDA_VISIBLE_DEVICES` 前两个字符串是否为 `2`、`3`；合法的 UUID 选择器也会
被该检查拒绝。服务器实际选择器尚未回传，此报错不能证明物理 GPU 分配错误。
修正命令在继承 D 环境的独立进程查询 CUDA UUID，结合 D 的 rank/device 证据与
`nvidia-smi` 的 UUID/卡号表核对实际分配；仅实际对应物理 2、3 才继续。
保留原脚本和失败报告，以新目录重跑相同范围；该修正不涉及功能代码或重新编译。

**历史重跑进度（2026-11-28，定位前用户回传）**：
`test/distributed/results/20261128T050046Z_pd_ep2_graph_reference_84b0cd0d/`
已通过 UUID 核对，D rank 0/1 分别对应物理 GPU 2/3；已停止旧 D（PID 5965），
启动完整 Graph 服务，P 和 PD Router 保留。当时回传日志未出现基线录制目录或退出码。
等待循环每 5 秒检查完整服务、对照 Router 及原生配置，最长 1800 秒；此前脚本只保存
最后异常而未打印中间原因，单凭该日志无法区分加载、Router 旧登记或配置核查失败。
当时仅安排采集健康响应、原生日志及就绪状态，未据此判定 GPU/Graph 失败或验收通过。

**就绪等待定位（2026-11-28，用户诊断回传）**：同一重跑目录下
`20261128T051236Z_diagnose_6220c397/` 显示 8300 完整服务 PID 7804 已健康，
实例 `full_ep2_graph`、启动编号 `8fa2392044f64050a64775de75373e41`，两个原生 rank
均 ready，Graph enabled=true、Prefix=false，尚无生成请求。8001 对照 Router
却同时登记 `full_ep2`（旧 boot、不健康）及 `full_ep2_graph`（当前 boot、健康），
两者均指向 8300。基线部署核查逐条校验 full 服务，旧记录与当前服务身份不符，
因此反复等待；不能把这段等待解释为仍在加载模型或 Graph 执行失败。
本轮提供仅重启 8001 的恢复命令，不停止完整服务、P 或 PD Router，不放宽身份校验。
若原后台编排尚未超时，登记恢复后可继续；若已超时，保留其失败结果，再单独恢复
录制，不能直接重跑包含停止 D/启动完整服务的旧脚本。登记清理缺陷单列 PD-34。

**约定范围（2026-11-28）**：继 PD-V46 后，保留 GPU 0、1 的 P 和现有 PD Router，
核查空闲、配置及进程身份后仅停止 8200 D，等待其原生 worker 退出。在 GPU 2、3
启动 8300 完整服务：Attention DP2/EP2、Attention TP1、内部 load、连续 KV、Graph 开启、
Prefix/回传关闭，不启用 batch_invariant 实验选项。复用兼容的 8001 对照 Router；
缺少时启动该 Router。沿用 PD-V44 的 Prompt Token ID，保持其余生成配置一致。

**通过标准**：15 个正式完整服务录制用例全部 PASS、退出码 0；21 个请求的输入、
输出及配置归档完整，报告摘要匹配。另列 1 个运行核查，确认两个 EP rank 均有实际
Graph 捕获和回放增量、组成员及服务启动身份稳定，P 的身份、原生状态及请求保持不变。
总流程和生成流程均成功后才记录本基线验收，不以录制成功代替 PD exact 对照。

**实现与命令边界**：C++ 负责服务调度及 EP 协调，CUDA 负责模型计算与 Graph；
Python 负责启动适配、后台录制和证据汇总。命令按参数构造新服务，不依赖对旧脚本文本
进行替换，不使用 pidfd_open；不停止 P 或 PD Router，不修改功能实现。
独立目录保存完整命令、PID、stdout/stderr、最终退出码、前后原生证据、归档位置及
Markdown/CSV/JSON/XLSX 报告。交付前进行静态 Review 与语法检查；未本地编译或运行 GPU。
当前状态统一见主表；服务器验收证据见本节开头，历史失败及恢复过程保留。

</details>

<a id="pd-v48"></a>

<details>
<summary>PD-V48｜第 7 步：Attention DP2/EP2 pull，D Graph 开启、Prefix 关闭</summary>

**重试验收证据（2026-11-28，用户服务器回传，非本地运行）**：

- 编排目录：`test/distributed/results/20261128T064956Z_pd_ep2_graph_pull_e8966b64`。
- 生成目录：`test/distributed/results/20261128T065306Z_pd_generation_f8495289`。
- 15 个正式入口用例全部 exact PASS，生成退出码 0；
  `attention_ep2_graph_pull_runtime` PASS，总退出码 0。
- P、D 两端各副本请求数均为 `[11,10]`；P 的 Graph 捕获、回放与 Eager Decode
  增量均为 `[0,0]`；D 双 rank 的 Graph 捕获增量为 `[1,1]`、回放增量为
  `[160,160]`，Eager Decode 增量为 `[0,0]`。
- D 端拉取增量为 504 批、1271660544 字节；运行核查报告 `passed: true`，
  约定的配对、双副本执行、完成及占用解除核查通过。
- 结论限于本项已约定的 pull / D Graph / Prefix 关闭组合；下一项验证同配置 push，
  不重录基线、不重启模型服务。此前编排失败证据保持原样，当前状态统一见主表。

**首次执行证据（2026-11-28，用户服务器回传）**：
`20261128T053142Z_pd_ep2_graph_pull_ba980dc8` 总退出码 1，
`attention_ep2_graph_pull_runtime` 报 `RuntimeError: 无法识别 8000 监听 PID`。
日志停在“停止 router，PID 7171；P 保持运行”，未进入完整服务切换或生成测试。
此结果保留为编排失败，不归因于 Graph、KV 传输或输出差异；PD-V47 的已验收基线不受影响。
当前只有异常信息，未取得当时 `ss` 原文和调用栈；不能断言 Router 一定已退出或端口一定空闲。

**恢复命令修正**：区分端口是否仍有监听与能否取得 PID；查询有监听但无 PID 时限时重查，
仍无法识别则非零退出并保留原始查询输出。发送停止信号前继续核对端口归属、启动身份及命令；
发送后等待原进程、相关 worker 和监听全部消失，不立即要求取得 PID，也不把“无 PID”当空闲。
重试先核对 P/完整服务与失败前证据一致、8200 空闲；8000 确认空闲时使用已保存的正式 Router
命令与现有认证恢复，再继续原 PD-V48 流程。未知占用不强杀、不绕过，原目录不覆盖，
重试目录保存脚本来源、摘要和逐次监听记录。仅调整 Python 编排；未改推理、Graph 或 KV 后端。
恢复命令交付前本地仅进行 Review、Python/Bash 语法检查，未编译或运行原生/GPU 测试；
服务器后续重试结果见本节开头。

**约定范围（2026-11-28）**：P 继续使用物理 GPU 0、1，Attention DP2/EP2、
Attention TP1、内部 load、Eager；停止物理 GPU 2、3 上的完整基线服务，使用原配置
启动 Graph D。两端 Prefix 与回传关闭；8000 PD Router 改为 pull，8001 对照 Router
不参与本轮离线对照，不重复加载完整服务。使用 PD-V47 已通过的
`20261128T051751Z_pd_generation_389a6f00/reference.json` 及其中的 Prompt Token ID。

**通过标准**：15 个正式入口 exact 用例全部 PASS、退出码 0；另列 1 个运行核查，
确认 P/D 各 21 个新请求、两个 Attention 副本均执行，配对及实际 GPU UUID 对应，
服务启动身份与 EP 组成员稳定；D 两个 rank 均有真实 Graph 捕获和回放增量，P 不进行
Decode；等待本轮交接完成及占用解除，确认 D 端实际拉取批数、字节数有增量。
生成与运行核查分别保存报告，两者通过才验收本项。

**实现与命令边界**：C++ 负责调度、EP 协调、交接及生命周期，CUDA 负责模型计算、
Graph 和 IPC；Python 负责启动适配、后台编排及证据汇总。命令仅复用已通过基线脚本
中的查询/校验助手，不执行原脚本主流程、不做字符串替换；复制助手源文件并保存摘要。
切换前核查服务配置、端口 PID、进程启动身份、空闲状态和 GPU UUID 映射；不依赖
pidfd_open，不强杀；保留 P，重启 8000 Router 清理本轮旧登记，但不据此宣称 PD-34 修复。
等待服务时保存并定期显示失败原因，超时及任何用例失败返回非零，保留原始证据。
独立后台目录保存命令、PID、stdout/stderr、最终退出码、前后证据及 Markdown/CSV/JSON/XLSX
报告；本地只做静态 Review 和语法检查，未编译或运行 GPU。本项不覆盖待讨论的统一 pull
改造、Prefix 开启、回传复用或性能；当前状态统一见主表。

</details>

<a id="pd-v49"></a>

<details>
<summary>PD-V49｜第 7 步：Attention DP2/EP2 push，D Graph 开启、Prefix 关闭</summary>

**验收证据（2026-11-28，用户服务器回传，非本地运行）**：

- 编排目录：`test/distributed/results/20261128T070505Z_pd_ep2_graph_push_1df4e90b`。
- 生成目录：`test/distributed/results/20261128T070510Z_pd_generation_22d7551e`。
- 15 个正式入口用例全部 exact PASS，生成退出码 0；
  `attention_ep2_graph_push_runtime` PASS，总退出码 0。
- P、D 两端副本请求数均为 `[10,11]`；P 的 Graph 捕获总数、捕获/回放增量及
  Eager Decode 增量均为 `[0,0]`。
- D 双 rank 的 Graph 捕获总数为 `[1,1]`，本轮捕获增量为 `[0,0]`，回放增量为
  `[161,161]`，Eager Decode 增量为 `[0,0]`。本轮复用已有 Graph，未新增捕获符合约定。
- P 端推送增量为 504 批、1271660544 字节；运行核查报告 `passed: true`，
  约定的双副本、配对、交接完成及占用解除检查通过。

结论限本项 Attention DP2/EP2、load、push / D Graph / Prefix 关闭组合，当前状态统一
见主表。多轮用例提供完整历史，未启用回传；不代表 Prefix 开启、历史 KV 回传复用、
完整批次不变性或性能已验收。Router 的 Transformers 后端提示未导致本轮失败。

**约定范围（2026-11-28）**：承接 PD-V48 已通过的部署：P 使用物理 GPU 0、1，
D 使用物理 GPU 2、3，两端 Attention DP2/EP2、Attention TP1、内部 load；
P 为 Eager，D 开启 Graph，两端 Prefix 与回传关闭。保留 P/D，仅将 8000 Router
从 pull 切换为 push；8001 不参与离线对照。复用 PD-V47 的
`20261128T051751Z_pd_generation_389a6f00/reference.json`，不重录基线。

**通过标准**：15 个正式入口 exact 用例全部 PASS、生成退出码 0；另列 1 个
`attention_ep2_graph_push_runtime` 用例，核查两端各 21 个新请求、两个副本均执行、
配对及物理 GPU UUID 对应、服务启动身份/配置与 EP 组成员稳定、交接完成及占用解除。
P 不进行 Decode；D 两个 rank 均有 Graph 回放增量且不回退 Eager。
已存在的 Graph 可复用，捕获总数应大于 0，捕获增量允许为 0，不要求每轮重新捕获。
实际 push 批数、字节数取 P 端本轮增量，均须大于 0。生成与运行核查分别保存报告，
两者均通过才验收本项。

**命令与实现边界**：C++ 负责调度、EP 协调、交接和生命周期；CUDA 负责模型、Graph
及 IPC；Python 负责后台编排、查询正式证据与报告。命令只加载 PD-V48 归档的查询助手，
不执行旧主流程、不做旧脚本文本替换。认证从运行中的 Router 恢复，不输出密钥。
切换前核对旧运行成功、离线基线完整、P/D 空闲及身份/配置未变；停止 Router 前核对
监听 PID、命令与启动时间，停止后等待原进程和端口监听均消失。有监听无 PID 时限时
重查，不能视为空闲；不依赖 pidfd_open、不强杀。保留原目录，另建独立运行目录，
保存命令、PID、stdout/stderr、退出码、前后证据及 Markdown/CSV/JSON/XLSX 报告。

本地仅进行静态 Review、Python/Bash 语法检查，未编译、未运行原生/GPU 测试；
当前状态统一见主表。本项不覆盖 Prefix 开启、回传、统一 pull 改造或性能验收。

</details>

<a id="pd-v50"></a>

<details>
<summary>PD-V50｜第 7 步准备：Attention DP2/EP2 Graph+Prefix 非 PD 基线</summary>

**复验通过证据（2026-11-28，用户服务器回传，非本地运行）**：

- 编排目录：`test/distributed/results/20261128T073114Z_pd_ep2_prefix_reference_c89175b5`。
- 生成目录：`test/distributed/results/20261128T073421Z_pd_generation_4314e258`；
  15 个基线录制用例全部 PASS、退出码 0，`reference.json` 归档完整。
- `attention_ep2_prefix_reference_runtime` PASS，总退出码 0；双 rank 的 Graph
  捕获均增加 1、回放均增加 140，Eager Decode 增量均为 0。
- 前缀命中增量分别为 9、7，复用 Token 增量分别为 2190、1674；
  `archive_complete`、`p_unchanged`、`pd_router_unchanged`、`passed` 均为 true。
- 前置核查允许 D 旧记录减少 21 条，均已释放且无错误；P/D 其他字段差异为空，
  两端 `deployment_check.json` 均通过。此为修正命令的复验结果，不改写首次失败现场。

本项限非 PD 基线与实际 Graph/前缀复用及归档核查；不替代后续 PD exact 对照，
也不关闭已有 Attention DP/EP 前缀一致性问题。当前状态统一见主表。

**首次编排失败（2026-11-28，用户服务器回传）**：

- 目录：`test/distributed/results/20261128T072227Z_pd_ep2_prefix_reference_52106785`。
- `attention_ep2_prefix_reference_runtime` FAIL，总退出码 1，原因为
  `RuntimeError: p 与上轮结束状态不同；未切换服务`。
- 失败发生在停止服务和启动生成之前，不是 Graph/Prefix 模型生成的失败证据。
  原命令将当前整份证据与 PD-V49 结束快照直接比较；服务会定期清理已经释放、满足
  过期条件的请求记录，整份快照相等不是合理的跨轮次前提。首次失败当时缺少字段差异证据，
  不能追认具体原因；后续修正命令的记录清理与其余字段核查证据见本节开头。

**编排修正**：前置快照比较及末尾 P 保持不变检查，都按请求/交接编号对齐历史记录；
仅允许旧记录在已释放且无错误时消失，新增记录、已有记录内容变化或未释放记录消失
继续拒绝。前置比较仍严格核对其余身份、配置、设备、组成员、健康、计数和资源状态。
保存每端的记录增删检查及其他变化字段，原失败报告不改写；独立目录后台复验。
只修正测试编排的两处比较，不改 C++/CUDA 功能或既定验收标准；本地仅静态检查，
未编译、未运行 GPU。

**约定范围（2026-11-28）**：承接 PD-V49 已通过的部署，停止物理 GPU 2、3 上的 D，
替换为同模型 Attention DP2/EP2、Attention TP1、内部 load 的完整服务；Graph 与 Prefix
均开启，回传和批次不变性开关保持关闭。物理 GPU 0、1 上的 P 及 8000 PD Router 保持
运行；重新启动 8001 对照 Router，避免旧实例登记干扰本次录制。

沿用 PD-V47 归档中的 Prompt Token ID 和生成参数，执行 15 个正式完整服务录制用例
（共 21 个请求），保存输出及配置；另列 `attention_ep2_prefix_reference_runtime`
核查双 rank 的 Graph 捕获/回放、前缀命中与复用 Token 增量，以及请求释放、归档完整性
和 P/PD Router 保持不变。生成与运行核查均返回 0，才验收本项。

**实现边界与执行**：C++ 负责调度和 EP 协调，CUDA 负责模型计算、Graph 与前缀缓存；
Python 仅负责服务切换、正式入口录制和证据核查。切换前检查旧运行成功、身份、配置、
空闲状态，并按 UUID 核实 D 的物理 GPU；停止时核对监听 PID、启动时间和命令，等待
原进程、worker 与端口全部释放，不依赖 pidfd_open。认证从现有进程恢复，不输出密钥。
只加载归档查询助手的函数定义，不执行旧测试主流程或对旧脚本做文本替换。

测试后台运行，新建独立目录保存命令、PID、stdout/stderr、退出码、前后证据和
Markdown/CSV/JSON/XLSX 报告；本地只做静态 Review、Python/Bash 语法检查，未编译。
本项录制成功不代表 PD exact 已通过，也不关闭已有 Attention DP/EP 前缀一致性问题；
对应 PD pull/push、其他执行配置及性能分别验收。当前状态统一见主表。

</details>

<a id="pd-v51"></a>

<details>
<summary>PD-V51｜第 7 步：Attention DP2/EP2 pull，P Eager / D Graph、双端 Prefix 开启</summary>

**验收证据（2026-11-28，用户服务器回传，非本地运行）**：

- 编排目录：`test/distributed/results/20261128T074703Z_pd_ep2_prefix_pull_cce92abb`。
- 生成目录：`test/distributed/results/20261128T075016Z_pd_generation_6c75361e`。
- 15 个正式入口用例全部 exact PASS，生成退出码 0；
  `attention_ep2_prefix_pull_runtime` PASS，总退出码 0。
- P、D 两端副本请求数均为 `[11,10]`；P 两个 rank 的 Graph 捕获/回放及 Eager
  Decode 增量均为 0。P 前缀命中增量为 `[9,6]`，原生复用 Token 增量为 `[2190,1163]`；
  本轮请求级 `local_reused` 分别为 `[2045,1023]`，与原生计数分别保留、不重复加总。
- D 两个 rank 的 Graph 捕获均增加 1、回放均增加 161，Eager Decode 增量为 0；
  D 的本地前缀命中/复用计数均为 0，符合本项不强制要求 D 本地命中的约定。
- D 本轮拉取 504 批、1271660544 字节；运行核查 `passed: true`，双副本、配对、
  阶段完成及占用解除核查通过。

结论限本配置的 PD 生成与运行核查；不覆盖同配置 push、回传或性能，不关闭已有
Attention DP/EP 前缀一致性问题。当前状态统一见主表。

**约定范围（2026-11-28）**：P 使用物理 GPU 0、1，D 使用物理 GPU 2、3；
两端 Attention DP2/EP2、Attention TP1、内部 load。重启 P 开启 Prefix，P 保持 Eager；
停止 GPU 2、3 的完整基线服务，改启相同 Graph+Prefix 配置的 D；8000 Router 切为 pull。
使用 PD-V50 已通过的 `20261128T073421Z_pd_generation_4314e258/reference.json`
及其 Prompt Token ID，不重录基线，8001 对照 Router 不参与离线对照。

**通过标准**：15 个正式入口 exact 用例全部 PASS、生成退出码 0；另列 1 个
`attention_ep2_prefix_pull_runtime` 核查两端各 21 个新请求、两个 Attention 副本均执行、
配对与实际 GPU UUID 对应、身份/配置/EP 组成员稳定，以及本轮阶段完成、占用解除。
P 不进行 Decode；两个 P 副本分别有原生复用 Token 增量或本轮请求 `local_reused`
正值，证明确实命中前缀；两类计数分别保留，不要求重复累加。D 双 rank 开启 Graph
和 Prefix，Graph 捕获总数及本轮回放增量大于 0，Eager Decode 增量为 0；D 不强制
要求本地前缀命中。D 端实际拉取批数和字节增量均大于 0。生成与运行核查均通过才验收。

**执行与实现边界**：C++ 负责调度/EP 协调、缓存及交接生命周期，CUDA 负责模型、Graph
和 IPC；Python 仅后台编排、调用正式测试入口与保存证据。复制并核对已通过脚本的查询
助手函数，不执行旧测试主流程，不使用易失配的脚本文本替换。服务切换前恢复认证、
核对配置/空闲/启动身份，并按 UUID 核实物理 GPU；仅允许已释放且无错误的历史记录
正常消失，其余字段变化继续拒绝并保存差异。停止服务时核对 PID、命令、启动时间，
等待原进程、worker 及监听全部退出，不依赖 pidfd_open、不强杀。

后台独立目录保存命令、PID、stdout/stderr、退出码、前后证据和 Markdown/CSV/JSON/XLSX
报告；所有 FAIL 保留并返回非零。本地仅静态 Review 和 Python/Bash 语法检查，未编译或
运行原生/GPU 测试。本项不实施待讨论的统一 pull 改造，不覆盖回传、性能或已有前缀
一致性问题的整体修复；当前状态统一见主表。

</details>

<a id="pd-v52"></a>

<details>
<summary>PD-V52｜第 7 步：Attention DP2/EP2 push，P Eager / D Graph、双端 Prefix 开启</summary>

**验收证据（2026-11-28，用户服务器回传，非本地运行）**：

- 编排目录：`test/distributed/results/20261128T080152Z_pd_ep2_prefix_push_36d92e16`。
- 生成目录：`test/distributed/results/20261128T080158Z_pd_generation_eee99220`。
- 15 个正式入口用例全部 exact PASS，生成退出码 0；
  `attention_ep2_prefix_push_runtime` PASS，总退出码 0。
- P/D 两端副本请求数均为 `[10,11]`。P 原生前缀命中增量 `[7,8]`、复用 Token
  增量 `[2182,2199]`；本轮请求级 `local_reused` 各为 1534，两类计数分别保留。
- P 两个 rank 的 Graph 捕获/回放及 Eager Decode 增量均为 0；D 各复用 1 次已有
  捕获，新增捕获为 0、回放各增加 161、Eager Decode 增量为 0。D 本地前缀命中
  和复用增量为 0，符合本项不强制要求 D 本地命中的约定。
- P 本轮推送 504 批、1271660544 字节；配对、完成释放与实际执行核查通过，
  `services_unchanged: true`、`passed: true`。

结论仅覆盖本配置的生成与运行核查，不覆盖 Eager/Prefix、回传或性能，不关闭已有
Attention DP/EP 前缀一致性问题；当前状态统一见主表。

**约定范围（2026-11-28）**：承接 PD-V51 已通过部署，P 使用物理 GPU 0、1，
D 使用物理 GPU 2、3；两端 Attention DP2/EP2、Attention TP1、内部 load、Prefix 开启。
P 保持 Eager，D 保持 Graph；回传及批次不变性开关关闭。P/D 模型服务不重启，
仅将 8000 Router 从 pull 切为 push，复用 PD-V50 已录制的
`20261128T073421Z_pd_generation_4314e258/reference.json`，不重复录制基线。

**通过标准**：15 个正式入口 exact 用例全部 PASS、生成退出码 0；另列 1 个
`attention_ep2_prefix_push_runtime` 核查两端各 21 个新请求、双副本均执行、配对与
物理 GPU UUID 对应、服务身份/配置与 EP 组稳定、本轮阶段完成及占用解除。P 双副本
分别有原生复用 Token 增量或请求级 `local_reused` 正值；P 不进行 Decode。D 两个
rank 均有 Graph 回放增量、不回退 Eager；允许复用已有 Graph，捕获总数大于 0，
不要求新增捕获。D Prefix 配置开启，不强制其本地命中。P 端本轮实际 push 批数与
字节增量均大于 0；确认 P/D 服务进程保持不变。生成与运行核查均通过才验收。

**实现与执行边界**：C++ 负责调度/EP 协调、前缀缓存和交接生命周期；CUDA 负责
模型、Graph 和 IPC；Python 仅负责后台编排、正式入口调用与证据核查。只加载上轮
归档的查询/校验函数，不执行旧主流程、不替换旧脚本文本。切换前按 UUID 核对物理
GPU，并核对基线、认证、配置、空闲状态；仅允许已释放且无错误的历史记录正常消失。
只对已核对身份的 8000 Router 发送停止信号，等待原 PID 与端口释放，不依赖 pidfd_open。
后台独立目录保存命令、PID、stdout/stderr、退出码、差异及前后证据，报告含
Markdown/CSV/JSON/XLSX；失败保留并非零退出。

本地仅静态 Review、Python/Bash 语法与助手契约检查，未编译、未运行原生/GPU 测试。
本项不扩展并行矩阵、不实施统一 pull 改造、不覆盖回传、压力或性能；当前状态统一见主表。

</details>

<a id="pd-v53"></a>

<details>
<summary>PD-V53｜第 7 步准备：Attention DP2/EP2 Eager+Prefix 非 PD 基线</summary>

**验收证据（用户服务器回传，2026-11-28）**：15/15 基线录制用例 PASS，生成与
总退出码均为 0；双 rank 的 Eager Decode 各增加 70，Graph 捕获/回放增量均为 0，
前缀命中增加 [9,7]、复用 Token 增加 [2190,1674]。归档完整、P/PD Router 保持
不变及运行核查全部通过。记录为本项验收成功；本地未代跑，不扩展为 PD exact 验收。

- 编排目录：`test/distributed/results/20261128T081458Z_pd_ep2_eager_prefix_reference_14a00f8f`。
- 基线录制目录：`test/distributed/results/20261128T081706Z_pd_generation_9a2de23d`。
- 后续对照使用该录制目录的 `reference.json`；对应 `runtime_check.json`、
  `summary.md`、`reference.path` 由用户回传确认。

**约定范围（2026-11-28）**：承接 PD-V52 已通过部署，保留物理 GPU 0、1 上的 P
以及 8000 push Router。停止物理 GPU 2、3 上的 D，在同一对 GPU 启动完整服务：
Attention DP2/EP2、Attention TP1、内部 load、Graph 关闭、Prefix 开启，回传及批次
不变性开关关闭；重新建立 8001 对照 Router，避免残留旧实例登记。
沿用 PD-V50 保存的 Prompt Token ID，录制新的完整请求/响应离线基线，供后续
Eager/Prefix pull、push 使用，不拿 Graph 基线直接代替 Eager 配置。

**通过标准**：原有 15 个正式入口录制用例全部 PASS、退出码 0，保存 21 个请求
与响应，归档配置、完整标记及报告摘要一致；另列 1 个
`attention_ep2_eager_prefix_reference_runtime` 核查双 rank 的 Eager Decode 增量及
前缀命中/复用 Token 增量均为正，Graph 关闭且捕获/回放为 0；配置、启动身份、EP 组
稳定，请求释放完毕，P/PD Router 保持不变。基线录制通过不代表 PD exact 对照通过，
也不关闭已有前缀一致性问题。

**实现和执行边界**：C++ 负责调度/EP 协调与前缀缓存；CUDA 执行模型 Eager 路径；
Python 仅进行后台编排、正式入口调用与证据核查。复用归档查询/校验函数，不执行旧
测试主流程，不替换旧脚本文本；按 UUID 核对物理 GPU，按 PID/启动时间/命令核对
待停止服务，等待 worker 与端口释放；认证从已确认服务恢复且不打印。仅允许已释放
且无错误的历史记录正常消失，其余变化仍失败并记录字段。每次使用独立结果目录，
保存命令、PID、stdout/stderr、最终退出码及 Markdown/CSV/JSON/XLSX 报告。
本地只做静态 Review、Python/Bash 语法与助手契约检查，未编译、未运行原生/GPU 测试。
当前状态统一见主表。

</details>

<a id="pd-v54"></a>

<details>
<summary>PD-V54｜第 7 步并行组合：Attention DP2/EP2 pull、双端 Eager+Prefix</summary>

**验收证据（用户服务器回传，2026-11-28）**：15/15 exact PASS，生成与总退出码
均为 0，`attention_ep2_eager_prefix_pull_runtime` PASS。P/D 两端副本请求数均为
[11,10]；P 前缀命中增量 [9,7]、原生复用 Token 增量 [2710,2182]，请求级
`local_reused` 分别为 [2045,1534]，两类复用统计不相加。D 的 Eager Decode
增量 [81,80]；两端 Graph 捕获/回放增量均为 0。D 本轮拉取 504 批、1271660544
字节；配对、释放、配置及 P 不重启核查通过。按约定范围验收成功，本地未代跑。

- 编排目录：`test/distributed/results/20261128T082651Z_pd_ep2_eager_prefix_pull_294f18f1`。
- 生成对照目录：`test/distributed/results/20261128T083001Z_pd_generation_900a6b45`。
- 证据来源：用户上传的两份汇总、退出码及 `runtime_check.json`；本项不关闭
  既有 Attention 前缀一致性问题，也不代表 D→P 回传复用通过。

**约定范围（2026-11-28）**：承接 PD-V53 已通过基线，保留物理 GPU 0、1 上
的 P；停止 8300 完整服务和 8000 push Router，在物理 GPU 2、3 启动 D，8000
改为 pull。两端均为 Attention DP2/EP2、Attention TP1、内部 load、Graph 关闭、
Prefix 开启，回传及批次不变性开关关闭；使用 PD-V53 保存的请求、采样参数与
离线响应，不重录基线、不修改 pull 功能实现。

**通过标准**：原有 15 个正式入口用例全部 exact PASS、生成退出码 0；另列 1 个
`attention_ep2_eager_prefix_pull_runtime` 核查两端双副本均实际承接请求，21 次
请求的 P/D 配对、物理 GPU UUID、完成状态、占用释放和无错误；P 每副本有实际
前缀复用，D 每副本有 Eager Decode 增量，两端 Graph 捕获/回放为 0；D 本轮
拉取批次/字节增量为正，配置、EP 组和启动身份稳定，P 进程不重启。D 不要求
独立命中本地前缀；D 的完成依据为 `completed`，不把 P 的 `prefill_done` 强套给 D。

**实现和执行边界**：C++ 负责调度、EP 协调、前缀复用和资源管理，CUDA 负责
模型 Eager 计算及 IPC 传输；Python 仅用于后台编排、正式入口调用和证据核查。
复用已归档的查询/进程管理函数，不运行旧主流程、不替换旧脚本文本；从已确认
服务恢复认证且不打印，先核验身份、GPU 与基线，再停止服务并等待端口/worker
释放。允许已释放且无错误的历史请求记录正常消失，不容许其他状态变化。
本地仅静态 Review、Python/Bash 语法及助手依赖检查，未编译、未运行原生/GPU。
每次后台运行生成独立目录、完整命令、PID、日志、退出码和 Markdown/CSV/JSON/XLSX
报告。通过本项不代表 push、回传、其他并行组合或既有前缀一致性问题通过。
当前状态统一见主表。

</details>

<a id="pd-v55"></a>

<details>
<summary>PD-V55｜第 7 步并行组合：Attention DP2/EP2 push、双端 Eager+Prefix</summary>

**约定范围（2026-11-28）**：承接 PD-V54 已通过部署，两端 Attention DP2/EP2、
Attention TP1、内部 load、Graph 关闭、Prefix 开启，回传及批次不变性开关关闭。
P 使用物理 GPU 0、1，D 使用物理 GPU 2、3，模型服务保持运行；仅重启 8000
Router，从 pull 切换为 push。继续使用 PD-V53 的 Eager/Prefix 非 PD 离线基线。

**通过标准**：原有 15 个正式入口生成用例全部 exact PASS、生成退出码 0；另列
1 个 `attention_ep2_eager_prefix_push_runtime` 核查两端双副本均承接本轮请求，
21 次请求配对一致、设备 UUID 正确、阶段完成且释放无错误；P 每副本有实际前缀
复用，D 每副本 Eager Decode 增量为正，两端 Graph 关闭且捕获/回放为 0；P 本轮
推送批次与字节增量均为正，P/D 配置、进程启动身份及 EP 组不变。D 的完成依据
为 `completed`，不要求其本地前缀命中或 `prefill_done`。生成和运行核查分别报告，
任一功能核查失败返回非零，保留原始证据。

**实现和执行边界**：C++ 负责调度、EP 协调、前缀复用和资源管理，CUDA 执行
Eager 模型计算及 IPC 推送，Python 仅用于后台编排、正式入口调用与证据核查。
复用已归档助手，不运行旧主流程、不改写旧结果；认证从确认过的服务恢复且不打印，
按 UUID/进程身份核验，只停止已确认的 Router 并等待端口释放；允许已释放无错误
的历史请求记录正常消失，其他状态变化仍失败。新建独立后台目录，保存命令、PID、
日志、退出码及 Markdown/CSV/JSON/XLSX 报告。命令已静态 Review、Python/Bash
语法与助手契约检查，本地未编译、未运行 GPU。当前状态统一见主表；本项通过仅完成
Attention DP2/EP2 同布局基础矩阵，不扩展为第 7 步所有并行组合通过。

**服务器证据（用户回传，2026-11-28）**：

- 编排目录：`test/distributed/results/20261128T083807Z_pd_ep2_eager_prefix_push_29865bda`。
- 生成目录：`test/distributed/results/20261128T083812Z_pd_generation_13df17b2`。
- 15/15 正式入口生成用例全部 exact PASS，生成与总退出码均为 0；
  `attention_ep2_eager_prefix_push_runtime` 核查 PASS。
- P/D 本轮请求数均为 `[10,11]`；P 每副本前缀命中增量为 `[8,8]`，原生
  复用 Token 增量为 `[2704,2199]`，请求级 `local_reused` 分别为 `[2045,1534]`，
  两类计数分别记录。
- D 每副本 Eager Decode 增量为 `[80,81]`；两端捕获总数、捕获/回放增量
  均为 0，P 的 Eager Decode 增量为 0。D 本地前缀命中为 0，不影响本项结论。
- P 端实际推送增量为 504 批、1271660544 字节；配对、完成释放及模型服务
  不变核查通过，`services_unchanged=true`。

以上为用户服务器结果，代理未在本地执行编译或 GPU 测试。本轮多轮用例提供
完整历史，不代表 D→P 回传复用；既有 Attention 前缀缓存一致性问题仍独立保留。

</details>

<a id="pd-v56"></a>

<details>
<summary>PD-V56｜第 7 步并行组合：普通 TP1→TP2 pull、双端 Eager / Prefix 关闭</summary>

**续验服务器证据（用户回传，2026-11-28）**：

- 总流程：`test/distributed/results/20261128T093742Z_pd_tp1_tp2_pull_resume_cd844223`。
- 生成报告：`test/distributed/results/20261128T093743Z_pd_generation_377fded2`。
- 保留 P=GPU 0（TP1）、D=GPU 2、3（TP2）及 8000 pull Router，重新采集的
  真实配置与原普通 TP2 离线基线严格一致，未更改基线或绕过页大小检查。
- 15/15 正式入口用例全部 exact PASS，含 1/128/511/512/513 Token、流式与
  非流式、首 Token、固定种子、并发 2/4 和三轮完整历史；生成退出码 0。
- `tp1_tp2_pull_runtime` PASS，总退出码 0、`passed=true`，标准错误为空；
  双端各 21 次请求，源 TP1 到目标 TP2 的分片配对、完成释放及服务身份保持
  不变核查通过。P rank 0 的 NCCL 调用 +504、Eager Decode +0；D rank 0/1
  的 NCCL 调用各 +3864、Eager Decode 各 +161。
- D 端本轮真实拉取增量：1008 个传输批次、1290338304 字节。通过范围仅为
  本项 TP1→TP2 pull、Eager/Prefix 关闭，不延伸为 push、反向 TP 或其他组合。
- 依据为用户服务器回传，代理未本地运行 GPU 或编译。现有服务未重启，仍沿用
  已加载的原生版本；独立 evidence 测试的新扩展回归另见 PD-E01，不混同为本次
  模型服务已切换新扩展。首次失败证据保留如下，当前状态统一见主表。

**首次服务器运行（用户回传，2026-11-28）**：

- 目录：`test/distributed/results/20261128T085912Z_pd_tp1_tp2_pull_d70982a5`。
- 原普通 TP2 基线的归档检查通过；旧 Router、P、D 已停止，新 P TP1（GPU 0）、
  D TP2（GPU 2、3）及 pull Router 已启动，并通过就绪查询。
- `tp1_tp2_pull_runtime` 在比较新 D 配置与离线基线时失败：
  `RuntimeError: D 配置与普通 TP2 基线不符`，总退出码 1。
  失败位于生成 launcher 调用之前，15 个 exact 用例及本轮 KV 传输核查尚未执行；
  不据此判断分片或模型计算错误。
- 用户随后回传诊断目录
  `test/distributed/results/20261128T091037Z_pd_tp1_tp2_config_diag_76bb04b4`：
  基线摘要未变化，生成未提交；仅 D 两个 rank 的 `page_len` 不同，基线均为 128，
  保存的首次快照均为 0，其余配置相同。
- 源码核查定位到证据采集顺序：先 `cache` 读到尚未创建执行器的默认状态，再
  `usage` 按需初始化普通 TP 页池；同一响应混合了初始化前后的状态。修正与控制
  回归独立记录在 PD-E01，不据此将本项标记通过。
- 当时的续验安排为保留当前服务，重新采集真实配置并与未修改的基线严格比较；不能把
  `page_len=0` 手工替换为 128 或跳过比较。实际配置匹配后，在新目录续验原有
  15 个 exact 用例及实际执行核查，保留原始 FAIL 记录。

**约定范围（2026-11-28）**：承接 PD-V55，切换至普通 TP 模式；P 使用物理
GPU 0（TP1），D 使用物理 GPU 2、3（TP2），GPU 1 空闲。两端 DP1、Attention
DP1、EP1，FP16、分页 KV、page size 128、cache tokens 2048；Graph、Prefix、
回传及 custom all-reduce 关闭，D 组内使用 NCCL。8000 Router 切为 pull。

**基线与切换**：优先复用 PD-V16 已验收的普通 TP2 非 PD 离线基线：
`test/distributed/results/20261127T111045Z_pd_generation_ce70244e/reference.json`。
在停止服务前核对归档完整性、汇总摘要、15 个 PASS、21 份请求、模型版本与普通
TP2/Eager/Prefix 关闭的配置，并从归档提取 Prompt Token ID。缺失或不匹配时
直接退出，保留当前服务；不混用 Attention EP2 基线。按当前服务身份和物理 GPU
UUID 核验后停止 Router、P、D，等待端口及 worker 退出，再启动新部署。服务可见
全部四张 GPU 以支持 IPC，计算仅分配上述三张 GPU；不把逻辑设备编号当作物理编号。

**通过标准**：原有 15 个正式入口生成用例全部 exact PASS、生成退出码 0；另列
1 个 `tp1_tp2_pull_runtime` 核查双端 21 次请求配对一致，源 TP1 完整 head 范围
拆至 D TP2 的两个目标 rank，UUID 和范围正确；P 完成 Prefill，D 完成生成且
两端无错误、占用释放；D 两个 rank 均有 Eager Decode 与 NCCL 调用增量，D
真实拉取批次和字节增量为正。运行期间配置与启动身份保持不变。对照配置要求
D 与完整 TP2 基线相同，P 的 TP1 与 D 的 TP2 差异属于本项预期；不要求 TP1
必须发生跨卡 NCCL 通信，不要求 D 的 `prefill_done` 为真。

**实现和执行边界**：C++ 负责正式调度、分片映射、交接和资源管理；CUDA 负责
模型 Eager 计算与 IPC 拷贝；Python 仅编排后台任务、调用正式入口和核查证据。
使用独立运行目录，保存命令、PID、日志、退出码以及 Markdown/CSV/JSON/XLSX
报告；失败保留证据，不覆盖旧结果。命令仅进行静态 Review 与 Python/Bash
语法检查，本地未编译、未运行 GPU。本项不覆盖反向 TP2→TP1、push、混合
Attention 部署、性能或待讨论的 pull 统一入口改造；当前状态统一见主表。

</details>

<a id="pd-v57"></a>

<details>
<summary>PD-V57｜第 7 步并行组合：普通 TP1→TP2 push、双端 Eager / Prefix 关闭</summary>

**约定范围（2026-11-28）**：承接已通过的 PD-V56。P 使用物理 GPU 0（TP1），
D 使用物理 GPU 2、3（TP2），FP16、分页 KV、page size 128，双端 Eager、Prefix
及回传关闭。保留模型服务，只把同一 8000 Router 从 pull 切为 push，不新增 Router。
复用 `20261127T111045Z_pd_generation_ce70244e/reference.json` 普通 TP2 离线基线。

**执行与通过标准**：后台执行原 15 个正式入口生成用例，要求全部 exact PASS、
生成退出码 0；另列 `tp1_tp2_push_runtime` 核查本轮双端各 21 次请求及一致的配对，
源 TP1 完整 head 范围到目标 TP2 两个 rank 的 UUID/分片覆盖，双端完成、无错误且
释放。P 完成 Prefill，D 两个 rank 均有 Eager Decode/NCCL 增量；P 端本轮推送
批次及字节增量为正，模型服务、原生 worker、配置与启动身份保持不变。
不要求 D 的 `prefill_done` 为真，不要求 P TP1 发生跨卡 NCCL。

核查区分旧请求与本轮请求，允许已释放且无错误的旧记录自然过期，不比较整个
动态快照。切换前验证原基线摘要、模型服务身份、配置、物理 UUID 与空闲状态；
自动从现有进程取得认证，检查 PID/启动时刻后只停止 Router，并等待进程和端口
均释放后再启动。结果写入独立目录，保留 PID、完整命令、日志、退出码、前后证据
及 Markdown/CSV/JSON/XLSX 报告；任何功能失败返回非零，旧结果不覆盖。

**实现边界**：正式推理/调度/分片/生命周期使用 C++，模型与传输使用 CUDA，
Python 仅用于后台编排、正式入口调用和证据核查。现有 P/D 沿用已加载版本；
重启的 Router 使用构建目录中的现有扩展。仅做命令 Review、Python/Bash 语法
检查和文档差异检查，未本地编译、未执行服务器或 GPU 测试。当前状态见主表；
本项不包含反向 TP、混合部署、其他 Graph/Prefix 配置或性能验收。

**2026-11-28 用户回传验收证据**（非代理自行运行）：

- 总流程：`test/distributed/results/20261128T094600Z_pd_tp1_tp2_push_0653f51d`。
- 生成报告：`test/distributed/results/20261128T094605Z_pd_generation_8df450ef`，
  15/15 exact PASS，生成与总流程退出码均为 0。
- P/D 各 21 次请求；P rank 0 的 NCCL +504、Eager Decode +0；D 两个 rank 的
  NCCL 各 +3864、Eager Decode 各 +161。
- P 端实际推送 1008 批、1290338304 字节；源/目标配对与 head 范围、完成释放、
  模型服务保持不变核查通过，`services_unchanged=true`、`passed=true`。
- 本次结论限 TP1→TP2 push、Eager/Prefix 关闭配置；不扩大为反向 TP 验收。

</details>

<a id="pd-v58"></a>

<details>
<summary>PD-V58｜第 7 步并行组合：普通 TP2→TP1 pull、双端 Eager / Prefix 关闭</summary>

**约定范围（2026-11-28）**：承接 PD-V57。P 使用物理 GPU 0、2（TP2），
D 使用 GPU 3（TP1），完整 TP1 对照服务使用 GPU 1；四卡独立分配。普通 TP、
DP1、FP16、分页 KV/page 128、tokens 2048，Graph、Prefix、回传及自定义
AllReduce 关闭。8000 为 pull Router，8001 只路由到 8300 完整服务。
使用在线完整 TP1 对照，不将旧 TP2 离线基线改写或用于 TP1 D。

**执行与通过标准**：原 15 个正式入口用例全部 exact PASS、退出码 0；
独立 `tp2_tp1_pull_runtime` 核查本轮 P/D/完整服务各 21 次请求，P/D 配对一致，
源两个 rank 的 UUID/head 分片完整覆盖到 D 单 rank；P 双 rank 有 NCCL 增量且
无 Decode，D 与完整服务有 Eager Decode 增量；P Prefill 完成，D/完整服务完成
输出，三者无错误且释放，D 本轮拉取批次/字节增量为正。完整服务与 D 的实际
模型、TP/副本数、Graph/Prefix、KV/page、自定义 AllReduce 配置严格相同。
不得把在线对照省略或把仅有成功启动当作生成通过。

**编排边界**：核对上轮已通过、现有配置/启动身份/物理 UUID/空闲状态后，
停止旧 P/D 和 8000 Router；8001 若已有同模型完整服务 Router，核对身份后
更新该 Router。等待原服务和 worker 退出、端口释放，再启动新 P/D、完整服务
与两个 Router。不停止其他未知进程，不使用 pidfd_open、不强杀。
认证从现有进程取得；允许已释放且无错误的旧请求自然过期，不比较动态快照整体。
运行期间保存部署、配对、完整命令、PID、日志、退出码及 MD/CSV/JSON/XLSX 报告，
每次新目录；生成与运行核查分别报告。完成后保留三个模型服务以便继续 push。

**实现边界与验证**：正式推理、调度、协议、KV 映射/生命周期采用 C++，模型计算
和 IPC 搬运采用 CUDA；Python 仅用于后台编排、公开入口调用与证据核查。
本地仅 Review 和 Python/Bash 语法、差异检查，未编译、未运行服务器/GPU 验收。
当前状态见主表。本项不覆盖反向 push、其他 Graph/Prefix、混合部署或性能验收。

**2026-11-28 用户回传的启动失败证据**（非代理自行运行）：

- 目录：`test/distributed/results/20261128T100137Z_pd_tp2_tp1_pull_664646da`；
  总退出码 1，`tp2_tp1_pull_runtime` 因新服务退出判 FAIL。
- 旧 8000/8001 Router 与旧 P/D 已停止；新 P、D、full 均在原生会话
  `wait_ready` 阶段收到 `session disconnected`，未进入 15 个生成用例。
- 原生日志分别位于该目录下 `p/20261128T100143Z_pd_10b20cd0/0`、
  `d/20261128T100143Z_pd_d632ac06/0`、`full/20261128T100143Z_pd_5db24c84/0`。
  本轮粘贴内容只有 Python 外层异常，尚无这些原生 stdout/stderr 的内容。
- 用户同时回传四卡显存均为 0。该状态与模型服务退出一致，但无法据此确定
  退出根因；Router 的可选 ML 框架提示不是本轮模型进程退出的证据。
- 下一步先采集原生启动命令、原生日志、动态依赖与内存状态，保留失败现场，
  不重复运行依赖旧服务仍在的切换脚本。根因确认后再决定修复/恢复方式。
  本轮仅查看代码、更新记录和准备只读诊断命令，未编译、未执行 GPU 验证。

**2026-11-28 原生日志定位及恢复命令修正**：

- 用户回传 `diagnose_20261128T101009Z_0b3f65c0.log`：三组加载权重均报
  `Qwen3 weights CUDA: out of memory`；动态依赖均可解析，容器
  `oom`/`oom_kill` 计数均为 0。
- 代理此前给出的启动参数把裸 `--tp 3`、`--tp 1` 错当 GPU 编号。正式进程
  后端将裸数字解释为卡数：P 原生命令为 `--devices 0,2`，D 为
  `--devices 0,1,2`，full 为 `--devices 0`；三组重叠使用 GPU 0，P/D
  还重叠使用 GPU 2。该错误属于本轮部署命令，不修改已验收的 PD-V56/V57。
- 恢复命令维持预定物理分配 P=[0,2]、D=[3]、full=[1]。P 可见顺序
  [0,1,2,3]、`--tp 0,2`；D 可见顺序 [3,0,1,2]、`--tp 1`；full
  可见顺序 [1,0,2,3]、`--tp 1`。可见列表使用物理 UUID，三者均保留全部
  四卡供 IPC 查询，并在新子进程中应用顺序，不在已初始化 CUDA 的进程中改映射。
- 权重加载前，用服务相同参数/环境调用正式 `build_parallel_plan`，逐服务核对
  TP 数、副本数、设备 UUID、物理 GPU 以及三组无重叠；全部通过后才启动模型。
  模型就绪后再次用对应环境核对实际 worker 映射，再执行原 15 个 exact 用例
  及原资源/传输核查。原失败目录保留，新建独立 retry 目录。
- 此次复用已启动的 8000 pull Router 与 8001 对照 Router；自动读取已有认证，
  先核对模型端口空闲及显存余量。不重新编译，不修改核心代码或第三方文件。
  本地仅 Review、Python/Bash 语法与差异检查；没有执行服务器或 GPU 验收。


**2026-11-28 用户回传的续验成功证据**（非代理自行运行）：

- 修正后运行：`test/distributed/results/20261128T101650Z_pd_tp2_tp1_pull_retry_4bde1d73`。
- 生成报告：`test/distributed/results/20261128T101949Z_pd_generation_5d6ac2e0`；
  15/15 actual output token IDs exact PASS，生成与总退出码均为 0。
- 三端各 21 次请求。P 两个 rank 的 NCCL 各 +504、Eager Decode 各 +0；
  D rank 0 的 NCCL +3864、Eager Decode +161；完整 TP1 对照 rank 0 的
  NCCL +3864、Eager Decode +140。TP1 的 NCCL 计数不作为跨卡通信证据。
- D 端实际拉取 1008 批、1290338304 字节；双源 rank/head 到单目标的合并、
  配对与释放通过，`reference_matches_d=true`、`routers_unchanged=true`、
  `passed=true`；服务及生成 stderr 为空。
- 原启动失败目录保持原样。验收范围限本项 TP2→TP1 pull、Eager/Prefix 关闭；
  不覆盖反向 push、其他 Graph/Prefix、混合部署或性能。下一项单列 PD-V59。

</details>

<a id="pd-v59"></a>

<details>
<summary>PD-V59｜第 7 步并行组合：普通 TP2→TP1 push、双端 Eager / Prefix 关闭</summary>

**约定范围（2026-11-28）**：承接 PD-V58 已通过部署，P 物理 GPU [0,2] 为
普通 TP2，D=[3]、完整对照=[1] 均为普通 TP1，DP1、FP16、分页 KV/page 128、
tokens 2048，Graph/Prefix/回传/自定义 AllReduce 关闭。复用三个模型服务和
8001 对照 Router，仅将 8000 从 pull 切为 push，继续使用在线同配置 TP1 对照。

**通过标准**：15 个正式入口用例全部 exact PASS；独立运行核查三端各 21 次
新请求，P/D 配对一致，双源 rank 的 UUID/head 完整覆盖单目标，P 双 rank 有
NCCL 增量且无 Decode，D/完整服务有 Eager Decode 增量。P Prefill 与 P/D
交接完成、三端释放且无错误，P 端本轮推送批次/字节均增加；模型服务身份、
配置、worker 及 8001 Router 不变，完整服务与 D 的配置一致。完整服务不发生
KV 交接，不要求其交接 `completed` 字段为真，实际输出由生成报告验证。

**编排与证据**：核对 PD-V58 成功快照、现有进程命令/启动身份/空闲状态，
按各服务自身 CUDA 可见顺序校验物理 UUID，不改动模型设备映射；允许已释放
无错误的历史请求自然过期。仅停止已核对的 8000 Router，等待进程退出与端口
释放，再启动 push Router；不使用 pidfd_open 或强杀。新建 UTC/随机 ID 目录，
后台运行，记录完整命令、PID、stdout/stderr、最终退出码，分别保存生成与
运行核查的 Markdown、CSV、JSON、XLSX 及部署前后快照；任一失败返回非零。

**实现边界与验证**：调度、协议、KV 映射/生命周期为 C++，模型计算与搬运为
CUDA，Python 仅用于服务入口、后台编排和证据核查。命令仅做本地静态 Review、
Python/Bash 语法检查，未编译、未运行服务器或 GPU 验收；当前状态见主表。

**2026-11-28 用户回传的验收证据**（非代理自行运行）：

- 总流程：`test/distributed/results/20261128T102905Z_pd_tp2_tp1_push_a4ff71ae`。
- 生成报告：`test/distributed/results/20261128T102911Z_pd_generation_ee019fb8`；
  15/15 actual output token IDs exact PASS，生成与总退出码均为 0，
  `tp2_tp1_push_runtime PASS`。
- 三端各 21 次请求。P 两个 rank 的 NCCL 各 +504、Eager Decode 各 +0；
  D rank 0 的 NCCL +3864、Eager Decode +161；完整 TP1 对照 rank 0 的
  NCCL +3864、Eager Decode +140。TP1 NCCL 计数不作为跨卡通信证据。
- P 端实际推送 1008 批、1290338304 字节；双源分片合并、配对、释放通过，
  `reference_matches_d=true`、`services_unchanged=true`、`passed=true`。
- 总流程 stderr 为空；Router 仅提示未安装可选 ML 框架，本轮 Tokenizer 与
  原生推理已正常完成，未因此判 FAIL。
- 本项限 TP2→TP1 push、Eager/Prefix 关闭；结合 PD-V56/V57/V58，普通
  TP1→TP2 与 TP2→TP1 的 Eager/Prefix 关闭 pull/push 四种组合已通过，
  不扩大为其他执行配置、混合部署、性能或第 7 步整体验收。

</details>

<a id="pd-v60"></a>

<details>
<summary>PD-V60｜第 7 步混合部署：Attention DP2/EP2 → 普通 TP1 pull、Eager / Prefix 关闭</summary>

**约定范围（2026-11-28）**：承接 PD-V59。仅将物理 GPU [0,2] 上的 P 从
普通 TP2 切为 Attention DP2/EP2、Attention TP1、load，采用连续 KV；D 继续
使用 GPU 3、普通 TP1、分页 KV/page 128、tokens 2048，完整同配置 TP1 对照
继续使用 GPU 1。全部 FP16、Eager，Prefix/回传关闭；8000 切为 pull，保留
D、full 与 8001 对照 Router，使用已有固定 25 Token 输入展开原 15 个用例。
无需重录基线或重新编译；本轮不扩大其他混合方向与 Graph/Prefix 测试矩阵。

P 的两张卡组成同一个 Attention DP2/EP2 组，每请求选择一个 Attention TP1
副本；其 KV 包含完整 head 范围，不能把 EP 组两个 rank 当成 TP2 分片。
新 P 保留四卡可见，UUID 顺序为 [0,2,1,3]，正式规划器选择前两卡。
先校验 CLI、实际规划及 UUID，无误后才停止旧 P 与 Router；等待旧进程、
两个 worker 和端口释放后启动新实例，不使用 pidfd_open 或强杀。

**通过标准**：15 个正式入口用例与在线普通 TP1 对照实际输出 Token ID exact
一致、生成退出码 0；独立运行核查三端各 21 次新请求，P 两个 Attention 副本
均有请求，P Prefill 完成且无 Decode，D/完整服务有 Eager Decode 增量。
P/D 同请求配对一致，源选中副本/目标单副本的物理 UUID、完整 head 范围、
Attention TP1 与目标 TP1、连续→分页布局正确。D 交接完成，三端无错误且
已释放，D 本轮拉取批次/字节增量为正；D/full 配置、boot、worker 及 8001
进程不变，测试期间新 P 也不重启。仅有生成 PASS 不能代替运行核查通过。

**证据与实现边界**：C++ 负责调度、协议、KV 映射与资源生命周期，CUDA
负责模型计算与 IPC，Python 只编排服务、调用正式生成入口及核查证据。
后台运行，独立 UTC/8 位随机 ID 目录；记录完整命令、PID、最终退出码、
stdout/stderr、设备规划、部署前后证据，生成与运行核查分别输出
Markdown/CSV/JSON/XLSX。身份、配置检查允许已释放且无错误的旧请求自然
过期，不以全快照相等阻塞切换。任一用例/核查失败保留证据并返回非零。

**服务器验证（用户回传，2026-11-28）**：

- 总目录：`test/distributed/results/20261128T103944Z_pd_ep2_tp1_pull_37d408ab`。
- 生成目录：`test/distributed/results/20261128T104251Z_pd_generation_1eafc387`；
  15/15 实际输出 Token ID exact PASS，生成及总退出码均为 0。
- P 两个 Attention 副本分别承接 11、10 次请求，Eager Decode 增量均为 0。
  D 与 full 各 21 次请求，Eager Decode 增量分别为 161、140。
- D 本轮拉取 504 批、1290338304 字节；运行核查 `ep2_tp1_pull_runtime` PASS。
  配对、连续→分页 KV、完成释放、在线对照配置一致、保留服务不变均核查通过。
- 可选框架提示未影响本次 Tokenizer 与原生推理验收；没有其他标准错误。

本项按约定范围验收，状态见主表；结果来源为用户服务器回传，本地未代跑、
未编译。本项不代表混合反向、push、其他执行配置、第 7 步整体或性能验收通过。
同配置 push 单列 PD-V61，不改变 PD-V60 的已通过结论。

</details>

<a id="pd-v61"></a>

<details>
<summary>PD-V61｜第 7 步混合部署：Attention DP2/EP2 → 普通 TP1 push、Eager / Prefix 关闭</summary>

**约定范围（2026-11-28）**：承接 PD-V60，只将 8000 Router 从 pull 切为 push。
P 物理 GPU [0,2] 继续为 Attention DP2/EP2、Attention TP1、load、连续 KV；
D 物理 GPU 3 继续为普通 TP1、分页 KV/page 128、tokens 2048，full GPU 1
为在线同配置普通 TP1 对照。保留 P/D/full/8001 的进程与原生 worker；全部
FP16、Eager，Prefix/回传关闭，固定 Prompt Token ID 与 PD-V60 一致。
无需更新功能代码、重新编译或重载模型。本次不扩大其他混合方向/执行配置。

**通过标准**：正式生成入口的原 15 个 case 实际输出 Token ID exact 全部 PASS、
生成退出码 0；独立运行核查 P/D/full 各 21 次新请求，P 两个 Attention 副本
均有请求、Prefill 完成且没有 Decode，D/full 有 Eager Decode 增量。
P/D 同请求配对一致，单副本完整 head 范围、源/目标 UUID、Attention TP1 →
普通 TP1 与连续→分页 KV 布局正确。P/D 交接完成，三端无错误且已释放；
D push 不要求 `prefill_done`，full 不要求 KV 交接 `completed`。
以 **P 端本轮** 推送批次与字节增量为正作为实际传输证据；D/full 配置一致，
三端模型服务配置、启动身份、worker 和 8001 进程保持不变。

C++ 负责调度、协议、布局与资源管理，CUDA 负责计算与 IPC；Python 只做
测试编排、正式入口调用及证据核查。沿用已验收的查询/停止/启动助手；校验
归档命令、进程身份、四卡 UUID、空闲与配对后才停止旧 Router，等待端口释放
后启动新 Router。不使用 pidfd_open、强杀或全快照相等条件。后台独立目录
记录命令、PID、退出码、stdout/stderr、配置与请求前后证据，并由既有报告器
生成 Markdown/CSV/JSON/XLSX；15 个生成用例与运行核查分别记录。

**服务器验证（用户回传，2026-11-28）**：

- 总目录：`test/distributed/results/20261128T105105Z_pd_ep2_tp1_push_be393099`。
- 生成目录：`test/distributed/results/20261128T105111Z_pd_generation_757c2054`；
  15/15 实际输出 Token ID exact PASS，生成及总退出码均为 0。
- P 两个 Attention 副本分别承接 10、11 次请求，Eager Decode 增量均为 0。
  D 与 full 各 21 次请求，Eager Decode 增量分别为 161、140。
- P 本轮实际推送 504 批、1290338304 字节；`ep2_tp1_push_runtime` PASS，
  `reference_matches_d`、`services_unchanged`、`passed` 均为 true，
  `kv_layout=continuous_to_paged`。配对、布局与完成释放核查通过。
- Router 仅有可选框架提示；生成与总流程标准错误为空。

本项按约定范围验收，当前状态见主表。结论来自用户服务器回传，本地未编译、
未代跑 GPU。至此本方向 Eager/Prefix 关闭的 pull/push 均已通过；反向与其他
执行配置独立待验，不扩大为第 7 步整体或性能验收成功。

</details>

<a id="pd-v62"></a>

<details>
<summary>PD-V62｜第 7 步反向混合部署：普通 TP1 → Attention DP2/EP2 pull</summary>

**后续范围（2026-11-28）**：P 普通 TP1、分页 KV；D Attention DP2/EP2、
Attention TP1、load、连续 KV；FP16、Eager，Prefix/回传关闭。在当前四卡
全互联 P2P 环境执行；优先复用同配置已验收的 Attention 非 PD 基线，使用前
校验归档、模型/执行配置及固定输入一致性，不以普通 TP1 基线替代 Attention 基线。

通过标准（2026-11-28 用户更新）：15 个原有正式生成 case 与对应基线按
exact → top5 → top5_near_tie 逐级接受；未通过单项 WARNING，三级均未通过或缺证据则 FAIL。
不运行 numeric；后续以下旧记录中的“exact 差异必定 FAIL”为当时标准，现已替代。
独立核查 D 两个 Attention 副本均处理请求、双端配对与物理 UUID/head 范围正确、
分页→连续布局正确、P Prefill/D Decode 实际执行、完成释放及 D 本轮拉取增量。
生成与运行核查分别报告，均成功且退出码为 0 后验收。C++/CUDA 继续走正式路径，
Python 仅做测试编排与证据核查。具体后台命令已准备，状态见主表。

**本次部署安排**：承接用户 PD-V61 成功目录
`test/distributed/results/20261128T105105Z_pd_ep2_tp1_push_be393099`。
将旧 D 的普通 TP1 配置改为新 P（GPU 3、8100），旧 P 的 Attention DP2/EP2
配置改为新 D（GPU 0、2、8200），8000 从 push 切为 pull。先核对已有服务
身份、参数、空闲、UUID，再通过正式 CLI 参数校验和设备规划；校验通过后
才停止 Router 和旧 P/D，并等待 worker 与端口释放。新 P 可见顺序为
[3,0,1,2]，新 D 为 [0,2,1,3]，各进程仍可见四卡供 IPC 使用；不使用裸
`--tp 3` 选择物理卡，不重编译、不修改功能代码或历史结果。

对照复用 `test/distributed/results/20261128T033907Z_pd_generation_536f636f/reference.json`，
使用该基线保存的固定 6 Token 输入展开原 15 个用例（长 Prompt 仍覆盖
1/128/511/512/513）。运行前核对归档完整、报告摘要与模型/Attention 配置，
启动后严格核对 D 与基线配置。GPU 1 的旧普通 TP1 完整服务及 8001 保持运行，
本轮不向其生成请求；其输出不能替代 Attention 基线。P/D 各 21 次新请求，
P Prefill 已完成且不 Decode，D 两个 Attention 副本都有实际 Decode；完成释放
条件按角色判断，pull 不强制源端 `completed`。P/D 配对一致，源单副本及目标
所选副本的完整 head 范围和物理 UUID 正确，D 拉取增量为正。

命令使用 Python 编排；日志、设备规划、完整命令、PID、退出码、部署与请求
前后证据写入新的 UTC/随机 ID 结果目录，生成和运行核查分别产出
Markdown/CSV/JSON/XLSX。保持原脚本及历史 FAIL/PASS 证据；任一核查失败返回非零。
本地仅静态 Review、Python AST（含嵌入规划代码）、Bash 语法及差异检查，
未编译、未代跑服务器或 GPU；首次服务器结果与后续定位见下文。

与 PD-V63 合计 30 个生成用例、2 项独立运行核查，作为此前建议的本轮四卡
基础并行方向收尾范围；不追加其他 Graph/Prefix 交叉矩阵到这 30 个用例。
扩展配置、规模及策略另列待验，完成本轮不等于第 7 步全量范围通过。


**首次服务器结果（用户回传，2026-11-28）**：

- 总目录：`test/distributed/results/20261128T110052Z_pd_tp1_ep2_pull_5ac24694`；
  生成目录：`test/distributed/results/20261128T110401Z_pd_generation_d98fff95`。
- 生成 13/15 case PASS，生成及总退出码均为 1。`sampling_fixed_seed` 首差索引 3
  （第 4 个输出 Token）；`concurrent4` 汇总首个异常的首差索引 6（第 7 个输出 Token）。
  并发组其余子请求是否也有差异，须读取各自 evidence，不能从汇总推定只有一个子请求失败。
- `tp1_ep2_pull_runtime` 因“15 个 exact 用例未全部通过”中止，运行核查只保存
  `generation_exit_code=1`；随后双目标副本、配对、释放、D 拉取增量的验收尚未完成。
  原脚本已在此门槛前保存 `services.after_generation.json`，可用于只读诊断。
- 用户回传 P/D 及规划 stderr 为空，Router 只有可选框架提示。现有证据只证明输出
  不一致，尚不能归因为 KV 搬运、普通/Attention 计算差异、采样或并发调度。
- 下一步先读取固定种子采样和 concurrent4 四个请求的 `.evidence.json`，保留双方
  Token 序列、参数、首差位置，并将流式响应请求 ID 与保存的配对/副本记录关联；
  非流式响应没有请求 ID 时不按请求顺序猜测。命令归档于
  [PD-V62 已有证据提取](pd_test_commands/PD-V62_collect_exact.sh)。
  本次不重新提交生成、不切换/重启服务，不降低 exact 标准，不将原 FAIL 改为 WARNING。

当前状态见主表；以上为用户服务器报告，本地只进行代码阅读、静态检查与记录更新。


**已有证据复核（用户回传，2026-11-28）**：

- 诊断目录：`test/distributed/results/20261128T111230Z_pd_v62_exact_diag_e29698a5`。
- 固定种子采样：6 Token Prompt，temperature=0.7、top_k=5、top_p=1、seed=20261126；
  前三个输出一致，第 4 个 reference=106758、actual=104756。非流式响应无请求 ID，
  未关联到目标副本，不按请求顺序猜测。
- 并发 4 的 request0/1/2 全部 exact；只有 request3 第 7 个输出
  reference=2073、actual=46553。四个请求为 512 Token Prompt、temperature=0 的贪心生成，
  不能将该差异解释为随机采样。request0/3 均在 D 副本 1，request1/2 在副本 0；
  同副本成功和失败同时存在，尚不能认定单副本故障。四次交接 ID 双端对应、
  D completed/released、P released 且错误为空；这些记录不能代替 KV 内容精确核查。
- 失败报告 Git `67bcb885`、基线报告 Git `6ac3c910`，测试进程加载的扩展 SHA256 不同。
  本地 fetch 后对上述完整提交做差异核对：功能源码仅有证据接口 usage/cache 查询顺序修正，
  未改模型计算/采样源码；其余为测试/文档变化。版本标签或扩展摘要差异本身不是已定位根因，
  也不能据测试进程元信息确认所有在线模型执行器产物。
- 下一步拟复验 3 种定位场景各两轮，共 6 次场景执行/12 次请求：原采样、
  原 request3 单独执行、原并发 4。保持当前 P/D/8000、输入参数与旧基线，
  不新增并行矩阵、不切换 Graph/Prefix/批次不变模式。保存每次 Token、首次分歧、
  与旧 actual 是否相同、请求对应副本及完成释放；任一 exact 差异仍 FAIL、非零退出。
- 脚本已保存至 [最小复验](pd_test_commands/PD-V62_replay_minimal.py)，本地仅 AST/静态 Review；
  尚未服务器运行。后续需复制到新独立结果目录并后台执行，记录命令/PID/日志/退出码，
  使用既有报告器生成 Markdown/CSV/JSON/XLSX。定位复验通过也不替代原 15 项与完整运行核查。


**验收口径讨论（2026-11-28）**：用户询问差异是否很大，并提出若语义相同，
是否有必要要求 exact。已核对现有 Token 数组：两条输出均为 8 Token，采样在
第 4～8 位不同（5/8），并发 request3 在第 7～8 位不同（2/8）；位置差异数量
不能直接量化语义差异，首差后的错位或生成分叉也不能按独立错误累计解释。
当时本地没有原模型 Tokenizer，拟只读提取服务器 evidence 中保存的响应文本；
该提取现已收到用户回传，见下方记录。暂不自动执行已准备的 6 次定位复验。
本次讨论尚未改动全项目比较/退出码规则或原验收标准；原 exact FAIL 及未完成的
运行核查状态保留。如果后续采用语义验收，应明确范围和判据，另记语义结论，
不将旧 exact 失败改写成完全一致；串请求、KV 内容/协议错误、泄漏等仍需独立核查。

**原失败运行接续确认（2026-11-28，最小复验前）**：用户先选择“已启动任务，我提供目录或输出”，随后
回传原总目录 `20261128T110052Z_pd_tp1_ep2_pull_5ac24694`、原生成目录
`20261128T110401Z_pd_generation_d98fff95` 的日志、报告与退出码。两者均为 1，
确认该任务已结束；报告仍为同一次 13/15 PASS，不是新增复验。运行核查仅有
`generation_exit_code=1`，不能把门槛中止解释为已发现独立传输/释放故障。
本次未回传新的最小复验结果，当前模型服务及其他任务状态仍需现场核查。
下一步已准备 [状态与响应文本只读提取](pd_test_commands/PD-V62_read_status_text.sh)：
使用 Python 标准库读取进程、近期运行目录、原任务 PID 与两条失败响应文本，
写入独立诊断目录；不发推理请求，不导入推理模块，不改旧证据。
代理仅做脚本 Review、Bash/AST 静态及差异检查，未连接服务器、执行该脚本、
启动测试、切换服务或编译。原 exact FAIL 与待验范围保留。

**响应文本与进程快照（用户回传，2026-11-28）**：只读诊断目录为
`test/distributed/results/20261128T114741Z_pd_v62_status_text_68a8a9d9`，
主机名 `557aa3be03a7`，采集输出 `errors=[]`。这是历史证据提取，不是新生成测试。

- 采样 reference 原文：` 位于中国北部，是中华人民共和国`；actual 原文：
  ` 位于中国东北部，是中华人民`。第 4 个 Token 起出现方位词变化，不是纯标点
  差异，不能直接判为语义等价。两边各 8 Token，末尾字符长度不同不另判漏字。
- 并发 request3 reference 原文（换行以 `\n` 表示）：`。请\n北京，简称“京`；
  actual 原文：`。请\n北京，简称京，`。可见片段的主要意思相近，差异主要为
  引号/逗号；仍保留贪心生成的 exact FAIL，不能据此排除数值或调度差异。
- 进程快照包含 P=20006、D=20007、Router=20008；对应监护 PID 为
  20003/20004/20005。后者显示原运行脚本路径是服务监护方式，不能因此判测试
  仍在执行。原总测试/监护 19964/19962、生成测试/监护 20306/20305 未列出；
  结合已记录的两个退出码 1，确认原测试已结束。近期目录没有新最小复验记录。
- 原生 TP/MoE 执行器和 worker 也在列表中，但本次没有 HTTP 健康、负载、
  当前启动身份或端口核查。旧目录的 16267/16752 等进程尚未逐个关联角色，
  不据旧脚本路径认定它们是重复测试或孤儿进程，不批量终止。
- 结论仅限这两个 8 Token 片段，不能据此量化完整模型质量下降，也未定位
  KV 内容、计算或采样根因。继续讨论验收口径；若按现行规则定位，复用已准备
  的三种场景各两轮最小复验，并在发请求前核对当前服务身份、健康和空闲。
  该复验没有新的执行证据；原 15 项与独立运行核查仍按原范围待验。

**最小复验命令准备历史（2026-11-28，后续执行结果见下文）**：用户询问下一步后，按现行验收口径建议执行
原采样、原 request3 单独执行、原并发 4，各两轮，共 6 次场景执行/12 次请求。
[后台启动包装](pd_test_commands/PD-V62_launch_minimal.sh) 已准备：独立启动锁
串行化提交，已有同阶段目录时只提示查看，不新增运行；公共 PD 测试锁已被占用
时拒绝提交。运行仍由原复验脚本持有公共锁，每个场景前核对原服务身份、配置、
worker、健康与空闲；失败不自动重启。包装复制脚本和原生成报告到新独立目录，
使用 nohup 保存 supervisor/test PID、完整命令、stdout/stderr、最终退出码及
既有四种格式报告。Shell 仅负责后台启动，Python 只做测试编排/证据核查，
C++/CUDA 正式推理路径保持原部署。仅做本地 Review、Bash/AST 与差异检查，
未编译、未代跑推理；命令准备时尚无服务器启动记录，后续用户结果见下文。
定位复验也不替代完整验收。

**最小复验结果（用户回传，2026-11-28）**：目录
`test/distributed/results/20261128T115530Z_pd_v62_replay_191dee94`，最终退出码 1，
stderr 为空。6 次场景全部 FAIL，共 12 次请求中 6 次 exact FAIL、6 次 PASS，
12 次的 `matches_original_actual` 均为 true。

- `v62_sampling_trial1/2`：首差索引均为 3，目标副本依次为 1、0，复现原采样输出。
- `v62_request3_alone_trial1/2`：首差索引均为 6，目标副本依次为 1、0，复现原
  request3 输出。失败在单独执行时也出现，无需四请求并发。
- `v62_concurrent4_trial1/2`：两轮均为 request0/1/2 exact PASS、request3 exact FAIL
  （首差索引 6），副本分配均为 [1,1,0,0]。四条输出均与对应原 PD actual 一致，
  request1/3 的副本分配与首次运行不同，也未改变对应输出。
- 各条打印记录 `error=null`。按本次复验脚本的执行顺序，输出这些汇总前已完成
  P/D 新请求集合对应、无错误与释放检查，随后才因 exact 差异抛错。这是定位
  复验中的局部检查；不代表 KV 内容精确一致，也不替代原独立运行核查。
- 本次证据不支持“仅并发触发”或“仅某个 D 副本异常”；贪心 request3 的稳定
  差异也不能用随机采样解释。仍未确认计算路径差异、KV 搬运或离线基线影响，
  不将稳定复现解释为已证明只是浮点误差。

**普通 TP 完整服务诊断准备历史（已执行，结果见下文）**：优先复用 GPU1 上的普通 TP 完整服务及 8001
正式入口，对原采样、原 request3 的完整请求参数各执行两轮，共 4 次请求。
先核对服务身份、模型/配置、健康与空闲；分别保存对旧 Attention reference 和
原 PD actual 的 exact 结果及首次分歧。普通 TP 与 Attention 是不同执行配置，
该项仅为跨路径诊断，不用普通 TP 输出替换 PD-V62 的 Attention 验收基线，
也不据匹配某一侧就认定根因。保留 P/D/8000，不切换、重启模型或重跑本轮最小
复验。用户请求执行命令后，已准备自包含的
[普通 TP 完整服务诊断脚本](pd_test_commands/PD-V62_tp1_full_control.sh)：Shell 负责
防重复启动、nohup 和独立日志目录，Python 仅负责正式 HTTP 入口调用与证据核查，
模型计算沿用原 C++/CUDA 服务。共 4 次 HTTP 请求，报告分别列 4 项执行/释放核查
及 8 项 exact 对照；两套旧输出不同，至少一侧 exact 会 FAIL，不能把比较失败
混同于执行异常。执行故障停止后续生成，但仍尽可能汇总已有输出和比较；exact
失败继续后续场景，保留证据并返回非零。启动前/每次请求前检查原配置、boot、
worker 与空闲，核对 8001 进程及 full 8300 路由；请求后核对唯一新请求、释放、
Eager Decode 增量及 P/D 没有新请求。报告使用原报告器输出 Markdown/CSV/JSON/XLSX。
命令准备时已做本地脚本 Review、Bash/嵌入 Python AST 与差异检查，未编译或代跑。
用户随后要求直接给出完整命令、不再新增/维护 `.sh` 命令归档；实际执行版本以
对话中完整命令及本轮结果目录中的 `run.py`、`supervise.py`、`command.json` 为准。

**普通 TP 完整服务诊断结果（用户回传，2026-11-28）**：目录
`test/distributed/results/20261128T121245Z_pd_v62_full_control_5a3915bf`，退出码 1，
stderr 为空。4 次请求的执行/释放检查全部 PASS；每次 8 个输出 Token、Eager
Decode 增加 7，均 released。8 项独立 exact 比较为 2 PASS、6 FAIL，原始差异保留。

- 6 Token Prompt 的固定种子采样：普通 TP 两轮均输出
  `[68990,101909,103926,103658,100022,33108,100733,99348]`，从首个 Token（索引 0）
  起同时不同于旧 Attention reference 和原混合 PD actual。两轮普通 TP 结果相同。
- 512 Token Prompt 的贪心 request3：普通 TP 两轮均输出
  `[1773,14880,198,68990,3837,102500,46553,3837]`，与原混合 PD actual 完全相同，
  与 Attention reference 的首次分歧仍为索引 6。该比较不受随机数序列干扰。
- 本次普通 TP 完整生成没有 P→D KV 传输；贪心输出与混合 PD 相同，增强了
  普通 TP/Attention 执行路径差异的线索，但输出一致不能证明 KV 逐元素正确，
  也不能确认具体算子或排除原交接路径的问题。4/4 执行 PASS 不替代 PD-V62 验收。

**采样对照的实现限制（2026-11-28 源码核查）**：

- 普通 TP 完整生成经 [tp_generate.cpp:103](../tools/src/tp_generate.cpp#L103)
  调用公共生成流程；[qwen3_generation.cpp:96](../src/distributed/qwen3_generation.cpp#L96)
  使用 `std::mt19937_64`，第 110 行将高 53 位转换为均匀数。
- Attention 完整服务和 Attention PD Decode 均经原生 PD 操作采样；完整服务的
  `full_prefill`/`step` 入口见 [pd_moe.cpp:167](../src/distributed/pd_moe.cpp#L167)，
  Decode 的 `step` 入口见 [pd_execution.cpp:426](../src/distributed/pd_execution.cpp#L426)。
  [pd_moe.h:134](../tools/src/pd_moe.h#L134) 使用 `std::mt19937`，第 139 行按
  32 位输出除以 2^32。相同 seed 不代表与普通 TP 使用相同随机序列。
- 同时核查历史基线提交 `6ac3c910` 和失败版本 `67bcb885`，相关实现差异已存在。
  此为源码证据，不替代全部在线执行器二进制版本核对。此前准备跨后端采样
  对照时未提前指出该限制；不能把本轮从首 Token 分歧全部归因于 KV/前向计算。
- 原 PD-V62 的 D 与正式 Attention 基线同属 Attention 采样路径，上述跨后端
  RNG 不同不能解释它们在第 4 个输出的原始差异，原 FAIL 不变。本轮只记录
  比较限制，不修改 RNG、不重录或覆盖已验收基线。跨执行器统一随机数语义
  的需求和兼容策略另行讨论。

**Logits 诊断准备历史（已执行，结果见下文）**：优先聚焦贪心 request3 第 7 个输出，在首次分歧前相同 Token
历史下核对候选/Logits 和 KV 内容，区分计算值差异与交接差异；仅靠生成 Token
还不能确认根因。现有公开 HTTP 入口不导出 Logits，需先确定正式路径的诊断
接入方式及必要的服务器验证范围，不绕过后端、资源管理或通过改 seed 配平输出。
**命令准备记录（2026-11-28；以下为执行前范围）**：复用已有原生
`Qwen3ProcessSession` / `QwenMoeProcessSession` 的 trace 功能，无需修改模型代码
或编译；不新增 `.sh` 归档，完整命令直接在对话提供。首先核对原任务已结束、
在线服务命令/boot/worker/空闲、GPU 映射及磁盘/在线原生产物摘要，再临时停止
GPU1 的 full 8300 和 GPU0/2 的 D 8200；保留 P 与两台 Router。使用原 request3
完整输入和贪心参数，普通 TP1 自由生成一次、Attention 两个 rank 各一次，共
3 次生成、10 项检查；保存完整 Logits，分别核对旧输出复现，并按 exact → top5
→ top5_near_tie → numeric 比较。Logits 只比较共同历史至首次分歧，数值超差
仅 WARNING，任何 exact/候选或执行 FAIL 仍返回非零。

测试使用独立目录、后台监护、公共测试锁及同阶段目录检查；保存 PID、命令、
日志、退出码和 Markdown/CSV/JSON/XLSX。结束或异常时尝试恢复 D/full 原配置，
恢复失败明确记 FAIL、不重复启动；新输出目录及 boot 单独保存为
`deployment.restored.json`，后续不能再直接使用旧 boot 快照复验。此为共享
C++/CUDA 计算路径的原生会话诊断，不是 HTTP/PD 交接路径 Logits 或 KV 内容
验证，也不替代 Attention 正式基线和原 PD-V62 验收。KV 内容诊断仍待接入。
仅做本地命令 Review、Python AST/Bash 语法检查；未编译、未代跑推理、未停止
服务器服务或提交新任务，不重复已完成的四请求对照。

**启动准备历史（2026-11-28 用户回传）**：长命令粘贴中断，随后使用不含
通配符的目录遍历确认当时未发现 V62 Logits 阶段目录、尚无启动记录。改为
短块准备命令曾完成检查，随后用户明确要求仍提供一条完整可执行命令，故不再
交付拆块流程；完整命令在内容 SHA-256/AST 校验和防重复检查通过后后台提交，
校验前不停止服务。命令 Review 同时修正比较函数与现有
报告器的重复状态参数冲突，补充 trace worker 未退出时禁止恢复加载重复模型。
本地以纯 Python 小样例验证比较 PASS、exact FAIL 保留证据并抛错两条分支，
12 块 Bash 语法、组装后 AST 与摘要核查通过；未编译或运行 GPU 测试。

**原生 Logits 诊断结果（用户服务器回传，2026-11-28）**：目录
`test/distributed/results/20261128T124641Z_pd_v62_logits_16089634`，退出码 1。
3 次独立贪心生成全部完成，每次 8 个输出及 8 步完整 Logits；10 项检查共
8 PASS、2 FAIL。两项 FAIL 均是普通 TP1 与 Attention rank 0/1 的 exact 差异，
不是执行失败；候选 top5/top5_near_tie 均 PASS，numeric 均 WARNING。

- 普通 TP1 输出 `[1773,14880,198,68990,3837,102500,46553,3837]`，精确复现原
  混合 PD actual；两个 Attention rank 均输出
  `[1773,14880,198,68990,3837,102500,2073,46553]`，精确复现旧 Attention 基线。
- 首差仍为第 7 个输出（索引 6），此处输入 Prompt 及前 6 个输出 Token 相同。
  普通 TP1 的 Token 46553/2073 Logit 分别为 24.589/24.444，选择 46553，领先
  0.145；Attention 的同两项为 24.635/24.929，选择 2073，领先 0.294。
  双方 Top5 Token 集合一致，前两名顺序翻转；两个已选 Token 都在对方 Top2。
  `near_tie_accepted=false`，候选通过不依赖宽松门槛，也不意味着 exact 通过。
- 数值诊断只比较共同历史下的前 7 步，atol=0.050、rtol=0.010；最大绝对误差
  0.944、平均绝对误差 0.046、超阈值 203011 个元素。首步最大误差已为 0.254，
  第 7 步最大/平均误差为 0.944/0.136、超阈值 107571；不能把第 7 个输出的
  Token 首差解释成数值差异才从该步开始。原始精度保留在服务器 JSON。
- 两个 Attention rank 的输出、所回传 Top5 和逐步数值统计相同；本次回传并未
  展示完整词表数组之间的逐元素比较，不据这些摘要断言全部 Logits 完全一致。
- 本次原生完整生成无 P→D KV 交接仍重现贪心差异，证明 PD 传输不是复现此
  差异的必要条件。temperature=0 的排序翻转也不由跨执行器 RNG 差异引起。
  已确认计算路径的 Logits 差异，但尚未定位具体层/算子或区分算术实现、KV
  计算布局等因素；本轮不证明原 PD KV 搬运逐元素正确，不解释原采样失败全部原因。
- `restore_services` PASS，`restore.result.json` 为 `errors=[]`，重启对象 D/full。
  原 full PID 16756、D PID 20007 已停止，新服务保持原配置；P 和两台 Router
  保持原启动身份。新部署快照在本目录 `deployment.restored.json`；后续服务核查
  必须使用此快照及 `restore_d/restore_full.command.json`、对应 PID，不能继续
  使用旧 D/full boot/worker 或重跑旧重放/切换命令。
- stderr 只有缺少 PyTorch/TensorFlow/Flax 的 Tokenizer 框架提示；结合 3/3 原生
  生成和恢复均 PASS，该提示不是本轮两项 exact FAIL 的原因。

**原计划定位范围（本次规则更新后不再作为接受前置，未执行）**：从同一 512 Token Prompt 的首次 Prefill 开始，核对两条路径
的最早张量差异，再决定是否需要细分专家 Gate/Up、Down 或其他算子，不能仅凭
最终 Logits 差异就预先判定某个算子错误或扩大替换范围。须先确认普通 TP 与
Attention 的逐层采集入口是否对齐，保持真实 KV/后端/同步语义；新逐层任务
尚未准备或提交。本轮已结束，不重跑 3 次 trace，原 PD-V62 仍未验收。


**本次规则应用（2026-11-28）**：两条原生贪心候选证据已按 Top5 接受，详见 PD-E02。
原采样用例仍只有输出 Token ID，不能仅凭 seed 或其他贪心用例的候选判通过；
当时待补齐采样候选证据及独立运行核查；后者现已由用户回传通过，见 PD-E03，不重启或重跑已完成诊断。
本次没有启动服务器任务，也未改写旧 exit_code 或报告。

**历史命令准备（2026-11-28；现已执行并回传通过，见 PD-E03）**：先独立复核原 V62 保存的
`deployment.before.json` 与 `services.after_generation.json`，输出新目录
`*_pd_v62_runtime_archive_*`。六项范围为归档完整性、历史服务身份/执行配置、
21 次请求完成释放、UUID/副本/KV 布局声明配对、P Prefill/D Decode 与 D 拉取增量、
未调用 full 服务状态不变；不验证 KV 内容逐元素相同，也不检查当前服务状态。
命令内含后台启动、防重复、PID/命令/退出码和四格式报告；直接粘贴，不新增 `.sh`。
原生成 FAIL 不阻止独立运行核查，但本报告绝不表示生成通过，候选采集链仍待接入。
本地完成静态 Review、完整命令 AST 检查及 5 组构造证据 CPU 检查，退出码 0；
覆盖原生成 FAIL 时独立核查通过，以及未释放、错误 UUID、无拉取增量、快照缺失的
非零退出分支。证据：`test/distributed/results/20261128T133417Z_v62_archive_review_cpu_c2666ce7`。
本地未编译、未启动 GPU 或服务器请求。

</details>


<a id="pd-e02"></a>

<details>
<summary>PD-E02｜V62 两条原生贪心候选证据按新规则重判</summary>

**范围与来源（2026-11-28）**：依据用户回传的原生诊断
`20261128T124641Z_pd_v62_logits_16089634` 文本，独立生成新规则报告：
`test/distributed/results/20261128T132049Z_pd_v62_policy_review_4da5cc4a`。
2/2 PASS、退出码 0；普通 TP1 分别与 Attention rank 0/1 的第 7 个输出不同，
已选 Token 互在对方 Top5，因此 exact WARNING、Top5 PASS、near-tie SKIP。
没有运行 numeric、模型推理或服务器命令。原报告、原退出码均保留。

Python 离线重判检查回传 Token 长度、首次分歧、两侧候选唯一性/顺序和双向包含，
保存来源文本及 SHA-256。Prompt 一致性与执行完整性沿用原报告声明；本地没有完整
词表数组，未重算完整 Logits。保存命令、PID、stdout/stderr、退出码及四格式报告。
仅接受这两项原生贪心候选对照，不替代原 PD 请求、采样、KV 正确性或独立运行验收。

</details>


<a id="pd-e03"></a>

<details>
<summary>PD-E03｜V62 原始运行快照的独立运行核查</summary>

**用户服务器回传（2026-11-28）**：目录
`test/distributed/results/20261128T133857Z_pd_v62_runtime_archive_935a45b1`；
退出码 0，6/6 PASS，stderr 为空，`runtime_check.json.passed=true`。
本次复核的是原任务保存的快照，没有发送生成请求、重启服务、检查当前服务或运行 numeric；
不是代理本地运行结果。

已验证约定的六项：归档完整性；历史服务身份及 Eager/Prefix 关闭配置；P/D 请求完成释放；
请求配对、物理 UUID、head 覆盖与分页→连续 KV 布局声明；实际执行与 D 拉取增量；未调用 full 不变。

- P/D 各 21 条唯一请求，按角色完成并释放；D 两个副本分配 [11,10]。
- P 的 NCCL 调用增加 504，Eager Decode 增加 0；D 两个副本 Eager Decode 增加 [81,80]。
- D 拉取增加 504 批、1271660544 字节；full 请求及执行状态不变。
- `generation_acceptance=NOT_EVALUATED`，原生成 `FAIL`、退出码 1 原样保留。
  本项不包含生成准确性、当前在线服务状态或 KV 内容逐元素一致性，不能据此将 PD-V62 整组通过。

本核查已结束，不重复提交。后续只调整既有输出比对规则（PD-06），超范围候选接口已撤回。
不能用另一执行路径的原生贪心候选替代原 PD 请求候选；缺失证据仍如实保留，不能据运行核查推定生成通过。

</details>

<a id="pd-e04"></a>

<details>
<summary>PD-E04｜历史候选接口回归（相关功能已撤回）</summary>

**范围纠正（2026-11-28）**：用户要求仅放宽输出比对，代理上一轮扩展到正式候选接口和
后台构建属于超范围实现，现已撤回。下列67项仅是撤回前版本的历史Python结果，
不是当前功能验收；不执行之前提供的构建命令，不要求因此重编译或重启服务。

**本地执行范围（2026-11-28）**：7 份后台报告，67/67 检查 PASS，退出码均0。
候选字段/请求摘要/位置/交接身份、采样非最大项、三级短路及全部不通过、首差比较、
损坏证据保留、HTTP与SSE传递、观察回调、异常会话清理、旧接口回归，以及构建命令准备和
失败报告。模型/协调器/编译器采用固定模拟数据或模拟进程；未编译或启动GPU。

证据均位于 `test/distributed/results/`：

- `20261128T135935Z_test_generation_candidates_7f547de4`：16项。
- `20261128T135935Z_test_pd_candidate_http_958bfec4`：6项。
- `20261128T135935Z_test_qwen3_candidate_session_4e9a180c`：6项。
- `20261128T135935Z_test_generation_alignment_15dcdeed`：14项。
- `20261128T135935Z_test_pd_generation_acceptance_ba7b2687`：4项。
- `20261128T135935Z_test_qwen3_session_d95ed647`：17项。
- `20261128T140328Z_test_pd_candidate_build_3b5fc260`：4项。

每份保存命令、PID、stdout/stderr、退出码及Markdown/CSV/JSON/XLSX。
通过仅限上述Python范围；C++黄金用例和Router控制检查已准备但未运行，不能替代服务器
编译、正式模型候选或PD-V62生成验收。源代码Review已检查默认关闭路径、候选绑定和错误清理。

</details>

<a id="pd-e05"></a>

<details>
<summary>PD-E05｜第 7 步续测前任务、恢复身份与已有证据核查</summary>

**用户服务器回传（2026-11-28）**：
`test/distributed/results/20261128T143100Z_pd_v62_resume_check_d73e7db3`，退出码0，
stdout的六项检查均PASS，stderr为空。未发送生成请求、编译或重启服务，不是代理本地运行。

- `existing_tasks`：未发现未结束的PD测试，公共测试锁可取得。
- `router_identity_and_idle`：8000/8001 Router与保存的进程启动身份相符，服务健康且无在途请求。
- `restored_p`、`restored_d`、`restored_full`：配置、boot、worker与最新恢复快照一致且空闲。
- `saved_evidence_inventory`：原采样和`concurrent4_request3`证据可读，actual/reference双方的
  候选字段均为空。两侧各8个Token，首差分别仍在第4、第7个输出。request3使用SSE，
  `response_fields=[]`不是输出缺失；它的Token与流式证据不能凭空补出候选分数。

该PASS仅表示上述核查在该时点通过，`generation_acceptance=NOT_EVALUATED`。
PD-E03历史运行核查和PD-E02原生贪心诊断结论保持；PD-V62两项正式生成仍待验。
用户随后明确选择“保留 V62 待验，继续 V63”。不重复提交旧复验或重新做候选接口改造；
V63 的 push 测试独立继续，V62 两项保持未决，不能因推进下一项而标为通过。

</details>

<a id="pd-v63"></a>

<details>
<summary>PD-V63｜第 7 步反向混合部署：普通 TP1 → Attention DP2/EP2 push</summary>

**后续范围（2026-11-28）**：接续 PD-V62，复用相同 P/D、输入、非 PD 对照
与执行配置，将传输模式切为 push。15 个生成 case 按当前三级规则逐请求接受；
独立核查双目标 Attention 副本、配对、分页→连续 KV、实际执行、完成释放、
模型服务不变及 **P 端本轮推送**增量。D 不以 `prefill_done` 作为完成条件。
生成与运行核查均成功、退出码均为 0 后验收，状态见主表。
该项和 PD-V62 为本轮四卡基础方向剩余两组，不替代扩展矩阵与后续步骤验收。

**执行准备（2026-11-28）**：用户已授权保留 V62 待验并继续本项。直接提供完整后台
命令，不新增或修改 `.sh`、模型候选接口或构建流程。复用 P=GPU3/8100、
D=GPU0/2/8200、Attention 离线基线及原输入；临时新增 8002 push Router，
原 8000/8001 Router 与 full=GPU1/8300 保留。启动检查公共锁、已有任务、
进程身份、最新恢复快照与端口；临时进程结束后清理，保留完整命令、PID、日志、退出码。

15 项生成包含 21 次请求；生成不全通过时仍执行独立运行核查，分别保存报告。
运行范围为身份与配置、21 次完成释放、UUID/分页到连续 KV 配对、Prefill/Decode
执行增量、P 推送及 D 无拉取增量、未调用 full 不变，共 6 项。候选证据缺失仍不能
接受生成差异；不运行 numeric，不修改 V62 历史结果。报告含 Markdown/CSV/JSON/XLSX。

本地只做命令 Review、内外层 Python AST、Bash 语法检查及后台 CPU 模拟检查：
`test/distributed/results/20261128T144646Z_pd_v63_command_static_71f3d829`，10/10 PASS，退出码 0。
覆盖生成 FAIL 后继续运行核查且总状态保留 FAIL、错误 UUID、缺请求、未释放、
错误拉取增量、worker 变化、快照失败报告、超时退出码及清理异常。
未编译、未运行模型/GPU，服务器 V63 尚未提交。

用户回传：首次命令在 `git merge --ff-only origin/sk` 因分支分叉而停止，后续测试未启动。
按用户要求移除 Git 同步步骤；新版完整命令仅使用服务器现有代码，不处理分支分叉。
仍核对现有三级规则，缺少必要代码时记录前置失败，不自动更新；测试逻辑与上述已检查版本一致。

**用户回传前置失败（2026-11-28）**：
`test/distributed/results/20261128T145415Z_pd_v63_push_9a4792bc`，退出码 1。
`preflight` 因现有 `generation_alignment` 无 `compare_token_ids` 而 ImportError；
`temporary_process_cleanup` PASS，stderr 为空。临时 Router、生成与运行核查均未执行，
不能将本次前置依赖错误解释为 PD push 功能失败。

重试命令复用该目录保存的运行代码；只读提取此前已 fetch 的 `91e940f4` 中两个测试
辅助文件至新结果目录，调整导入及生成入口路径，保存源提交、原/新命令与辅助文件摘要。
不执行 fetch/merge、不修改仓库源码或历史目录、不重启模型。重复任务检查仅放行上述
已结束且未启动 Router/生成子进程的失败目录，其余 V63 目录继续阻止重复提交。
三级规则、15 项生成与独立 6 项运行核查范围不变；缺候选仍不能接受，不运行 numeric。

本地 Review、Python AST、Bash 语法及后台 CPU 兼容检查已完成：
`test/distributed/results/20261128T145817Z_pd_v63_retry_cpu_19e27367`，13/13 PASS，退出码 0。
新增检查覆盖旧辅助文件存在时优先加载结果目录版本、复制后的生成入口导入、exact 接受、
差异 WARNING 与缺候选 FAIL；其余清理、运行核查与失败退出检查保留。未编译、未运行 GPU；
修正命令尚待用户服务器执行。

**用户服务器回传重试结果（2026-11-28）**：
`test/distributed/results/20261128T150027Z_pd_v63_push_retry_b1091c81`。
本轮已结束，总退出码 1；`preflight`、`push_router_ready`、`runtime_verification`
及 `temporary_process_cleanup` 均 PASS，`generation_acceptance` FAIL。
首次等待出现 Connection refused 后已正常就绪；本轮 stdout/stderr 与退出码表明临时进程
清理已完成，不能继续当作未结束任务或重新提交同一命令。

- 生成子目录 `generation`：15 项中 13 项 actual Token ID exact PASS；采样首差第 4 个
  Token、并发 4 汇总首差第 7 个 Token，均因候选证据缺失而 FAIL，生成退出码 1。
  exact 差异按新规则保留 WARNING；候选未执行不能记为 PASS，不运行 numeric。
- 这两处用例类型与首差位置和 V62 报告一致；目前回传未含 V63 各请求完整 Token 数组，
  不能认定整个序列完全复现 V62，也不能仅凭并发汇总定位到具体 request3。
- 独立运行 6/6 PASS、退出码 0，证据与范围见 PD-E06；该通过不覆盖生成准确性。
- Router 记录未检测到 PyTorch/TensorFlow/Flax 的提示；本轮随后已就绪并完成实际请求，
  生成报告的失败原因为缺候选证据，不能将此提示当作本轮失败原因。

后续先离线对照本轮与 V62 已保存的完整请求、实际 Token、基线 Token 与首差，确认
push/pull 是否出现相同输出差异。该对照尚未执行；不重跑 15 项、不新增候选接口、
不更新仓库或编译。两方向尚未接受的正式生成用例继续保留待验，原 FAIL/退出码不覆盖。

</details>

<a id="pd-e06"></a>

<details>
<summary>PD-E06｜V63 push 独立运行核查</summary>

**用户服务器回传（2026-11-28）**：
`test/distributed/results/20261128T150027Z_pd_v63_push_retry_b1091c81` 中
`runtime/exit_code=0`、`runtime_check.json.passed=true`，6 项均 PASS。
本项只验该部署与本轮请求的运行证据，生成准确性及整组结论仍见 PD-V63。

- 身份与配置：P 普通 TP1、D Attention DP2/EP2，Eager/Prefix 关闭；模型服务配置及
  boot/worker 身份核查通过。
- 完成与释放：P/D 各新增 21 条唯一请求，完成、释放及错误检查通过。
- 配对与布局：P/D 请求配对、物理 GPU UUID、head 覆盖及分页→连续 KV 布局核查通过；
  两个 D 副本分别承接 11/10 条请求。
- 实际执行：P NCCL 调用增量 504、Eager Decode 增量 0；D 两副本 Eager Decode
  增量 81/80。
- push 传输：P completed_batches 增量 504、copied_bytes 增量 1271660544；
  D 对应两项增量均为 0。
- 未调用的 full 服务：请求与执行状态未变化。

临时进程清理另在总流程报告中为 PASS。以上均来自用户服务器回传，不是代理本地 GPU
运行；不证明 KV 内容逐元素相同，不代表性能验收，也不覆盖两项未通过的生成比较。

</details>

<a id="pd-e01"></a>

<details>
<summary>PD-E01｜普通 TP 冷启动证据页大小</summary>

2026-11-28 因 PD-V56 的首次配置检查失败定位：普通 TP 尚未创建执行器时，
`cache` 查询返回默认页长度 0；同一次证据请求随后执行的 `usage` 已初始化
页池，但此前取得的 `states` 未刷新。C++ 证据接口改为先 `usage`、后 `cache`，
保持既有初始化路径和严格配置比较，不修改模型、分页布局或第三方代码。

Python 控制回归新增 `ordinary_tp2_cold_page_len`：注入双 rank 尚未初始化的
状态，以及真实页长度 256，要求首次证据直接返回 256，并与后续快照一致，
防止硬编码 128。`evidence` 共 10 个独立用例，使用正式 C++ 接口；状态由测试
注入，不执行模型计算。通过标准是 10/10 PASS、退出码 0；该回归与 PD-V56 的
真实生成验收分别记录。原 PD-V43 九个历史用例的验收结论保留。

**服务器验证（用户回传，2026-11-28）**：

- 目录：`test/distributed/results/20261128T092538Z_pd_evidence_a8c26f51`。
- 10/10 用例全部 PASS，退出码 0，标准错误为空；冷启动双 rank 返回页长度 256，
  `cold_matches_initialized=true`。普通 TP、Attention 副本与 EP 组规模、非法 rank/device
  拒绝及基线配置检查均通过。本项仅为原生证据接口的控制回归。
- 代理本地仅静态 Review、Python 语法与差异检查，未编译或运行上述回归/GPU；
  通过结论来自用户服务器结果。现有 P/D 未重启，仍使用已加载版本；不得将独立
  测试进程的新扩展验收表述为现有服务已经切换版本。

随后用户回传 PD-V56 续验通过：现有服务不重启，重新读取已初始化的实际状态，
与原基线严格匹配后完成模型生成和传输核查。该结果不代表重启后的新扩展冷启动
GPU 验证；历史配置和失败报告保持原样。当前状态统一见主表。

</details>

<a id="pd-01"></a>

<details>
<summary>PD-01｜C++/CUDA 核心迁移｜部分验收</summary>

**验证证据（用户确认，2026-11-27）**：本次 C++/CUDA 版本编译与加载、protocol、Router、GPU IPC 四项通过，见 [PD-V01](#pd-v01) 至 [PD-V04](#pd-v04)；普通 TP1→TP1 的 pull、push 生成对照分别见 [PD-V06](#pd-v06)、[PD-V07](#pd-v07)。这些证据不覆盖其他生成组合、完整生命周期和压力；当前状态及下一步统一见上方主表。

原始需求与历史记录：

- [ ] **PD 核心逻辑迁移到 C++/CUDA。** 按 2026-11-26 确认的范围，将服务内调度、
  Attention DP/EP 联合轮次、Router 八种策略与服务管理、PD 协议与流程、KV 映射、
  交接状态及资源管理、历史 KV、生成与输出控制迁入 C++。CUDA IPC、异步拷贝和
  完成事件由 C++ 直接调用 CUDA Runtime；复用现有模型和算子。
  Python 保留 CLI、HTTP/Tokenizer、数据对象、原生接口及结果迭代器适配，测试与报告保留 Python。
  新增 `fastllm_pd_core` 构建/打包入口，旧 Python 核心实现不作为回退。
  实现：迁移代码已接入；静态 review 与接口检查已执行，本地未编译。
  2026-11-27 服务器构建在 `pd_tasks.cpp` 的 `py::float_(0)` 处失败：整数参数同时匹配
  float/double 构造函数。已将传输计时默认值和副本 KV 使用率初始值两处统一改为
  `py::float_(0.0)`；已复查其余同类调用，待服务器重新编译验证。
  验证：尚未执行迁移后的协议、Router、GPU IPC、模型生成及生命周期回归，不标记验收成功。
  下一步：服务器构建原生扩展和执行器，按原有测试矩阵重新验收。
  模块、语言边界及命令见[原生迁移记录](../docs/pd_disaggregation/NATIVE_MIGRATION.md)。

</details>

<a id="pd-02"></a>

<details>
<summary>PD-02｜单机 PD 八阶段整体交付｜部分验收</summary>

**验证证据（用户确认，2026-11-27）**：迁移后的 C++/CUDA 版本通过四项基础验证、非 PD 单请求基线，以及 [PD-V06](#pd-v06)、[PD-V07](#pd-v07) 的 pull/push TP1→TP1 生成对照。2026-11-26 的迁移前结果继续单独保留；这些通过范围不覆盖其余部署/配置、压力及性能，当前状态及下一步统一见上方主表。

原始需求与历史记录：

- [ ] **按八阶段计划实施单机 PD 分离。** 2026-11-26 用户授权开始全量代码实现。
  实施计划见 [IMPLEMENTATION_PLAN.md](../docs/pd_disaggregation/IMPLEMENTATION_PLAN.md)。
  当前为八阶段首版代码接入（未验收）：JSON 身份与布局握手、KV 映射、CUDA IPC、异步管理、分页 KV、
  P/D 推送与拉取、逐层通知、D→P 保留/拉取、D 本地重算及独立采样状态、八种 Router 策略、
  健康/注册/注销/重试/统一输出、完整服务 Router 入口；Qwen2 MoE 普通 TP、Attention DP/EP
  联合轮次与连续 KV GPU 交接缓冲、内部 `load`、P 本地缓存优先与远端缺失部分拉取已添加源代码。
  尚未完成：服务器编译、四种混合部署验收、完整并发/抢占压力与原生 rank 故障矩阵、
  原有完整推理回归、性能结果和真实重叠证据；已有 Attention DP/EP 问题保持原状态。
  已添加 41 个 CPU 协议用例、20 个 HTTP Router 故障用例、24 个实际 GPU IPC 用例、
  每部署组合 15 个正式生成场景、7 个真实服务生命周期场景及 6 个性能用例（每项 5 轮）、后台启动器和四格式报告，
  运行范围、部署矩阵与验证步骤见 [RUNNING.md](../docs/pd_disaggregation/RUNNING.md)。
  验证：本地仅执行静态检查，未编译或运行 GPU 测试。2026-11-26 用户回传服务器报告：
  CPU 协议 41/41、HTTP Router 20/20、GPU IPC 24/24 均 PASS，退出码均为 0；
  IPC 使用 V100 的 GPU 0、1，逻辑 TP4 复用物理卡，不代表四卡模型部署验收。
  原生服务器构建失败，修复跟踪见下列事项；模型端到端、压力和性能验证仍未完成，不标记整体验收成功。
  下方条目的既有日期记录保留作为历史设计状态；2026-11-26 的实现进度以本条及运行说明为准。

</details>

<a id="pd-03"></a>

<details>
<summary>PD-03｜MoE KV 使用量 JSON 构建修复｜部分验收</summary>

**当前状态（2026-11-27）**：实现：已实现；验证：已通过（构建检查）；验收：部分验收。
**下一步**：核对 KV 使用量响应及真实模型对照。

**本次验证更新（用户确认）**：本次编译与加载通过已覆盖原生执行器构建，见 [PD-V01](#pd-v01)；当前不再等待构建复验，KV 使用量响应内容与真实模型对照仍单独核验。

原始需求与历史记录：

- [ ] **PD MoE 原生构建：修复 KV 使用量响应的 JSON 初始化语法。**
  记录日期：2026-11-26。服务器证据：`20261126T151441Z_pd_build_4ba8653c`，构建退出码 2；
  `pd_moe.h` 的 `usage` 分支嵌套初始化少一个右花括号，导致 `fastllm_moe_generate` 编译失败。
  实现：已把 worker 对象与外层响应拆开初始化，保持原字段、局部 rank 0 和使用率计算不变。
  验证：已 Review 返回字段及接收方，文本括号配对与差异空白检查通过；未在本地编译。
  下一步：服务器重新构建三个原生程序，确认构建通过，再继续真实模型 PD/非 PD 对照；尚未验收成功。

</details>

<a id="pd-04"></a>

<details>
<summary>PD-04｜GGUF 完整版本升级与 AVX 兼容｜未验收</summary>

**验收范围**：完整上游版本及校验清单一致；服务器构建、AVX 路径、GGUF 元数据、量化、
模型映射及正式模型回归。当前状态统一见总览表。

**2026-11-27 方案更正**：将 FastLLM 上游 `e33b3cb7` 中两个文件复制进来属于修复回移，
不能据此宣称整个 GGUF 组件已升级；该次局部替换已撤销。
随后经用户确认，按 FastLLM 上游完整 `third_party/gguf/` 子树重新导入，固定提交
`e33b3cb795119e9d0b00d65b9c9991c4ca054483`。全部 7 个文件与上游逐字节一致，
其中 4 个文件相对升级前变化，3 个本来就一致；公共头文件未变。
在 `tools/third_party/` 记录来源、提交、完整清单、Git tree/blob 与 SHA-256，提供离线完整性校验；
组件内不新增本地补丁，FT 自有 `cpudevice.cpp` 的三处 C++ 指令集条件修正保留。
已 Review 完整升级中的元数据、反量化和映射变化及 FT 调用兼容性；静态完整性检查通过，
未本地编译或执行模型/数值回归。此前服务器 PASS 不覆盖本次新版本。
详情见[完整组件升级说明](../docs/pd_disaggregation/NATIVE_MIGRATION.md#2026-11-27gguf-完整组件升级与-cpu-指令集适配)
和[版本记录](../tools/third_party/README.md)。

**本次验证更新（用户确认）**：本次服务器编译与加载已通过，见 [PD-V01](#pd-v01)。`79a0f60f` 补丁仍已随 `986b9685` 回退；尚未回传本次 CPU 架构和构建配置，不能据此认定已恢复补丁或覆盖全部 AVX 兼容条件。后续适配仍须位于 third_party 之外。

原始需求与历史记录：

- [ ] **PD 原生构建前置：修复 GGUF 的 AVX 非 AVX2 编译路径。**
  记录日期：2026-11-26。服务器证据：`20261126T153130Z_pd_build_61708baf`，
  `fastllm_tp_worker` 所依赖的 GGUF 编译报错：缺少 `hsum_i32_4`、`mul_add_epi8_sse`，
  且 AVX 分支无法访问仅在 AVX2 下定义的 `hsum_float_8`。
  实现：补齐 SSE 辅助函数并调整条件编译范围；对共享的位/半字节展开和整数点积辅助函数，
  增加按两个 128 位向量计算的 AVX 兼容分支，避免继续调用 AVX2 专用整数指令；不强制提高 CPU 指令集要求。
  验证：已 Review 通道顺序、整数乘加及归约语义；文本条件分支检查通过，原有八个 AVX2 辅助函数的函数体保持不变，
  AVX 分支的指令名称检查与差异空白检查通过。未在本地编译，未执行量化数值回归，不标记验收成功。
  下一步：服务器重新构建三个原生程序，并验证 AVX 路径的量化输出；构建通过后继续真实模型 PD/非 PD 对照。

</details>

<a id="pd-05"></a>

<details>
<summary>PD-05｜GGUF IQK R4 指令集兼容｜未验收</summary>

**验收范围**：服务器验证 CPU 能力选择、普通点积路径及正式模型，不强制启用 AVX2/FMA。
当前状态统一见总览表。

**2026-11-27 方案更正**：与 PD-04 相同，按上游提交替换单个 IQK 文件不视为完整依赖升级，此次局部替换已撤销。
后续已随 PD-04 完整升级到同一个上游版本，IQK 文件保持该版本原样。
上游在 CPU 编译能力不足时关闭重排内核，FT 沿用普通路径；无 AVX2 时 IQ2_XS、IQ2_S、IQ3_XXS
的普通点积仍未提供，不能把构建兼容理解为所有 IQ 格式均可计算。
已 Review 入口和重排条件，未本地编译，未执行量化或模型输出回归；验收仍待服务器完成。

**本次验证更新（用户确认）**：本次服务器编译与加载已通过，见 [PD-V01](#pd-v01)。`fa8cc03c` 补丁仍已随 `986b9685` 回退；本次通过不等于已恢复补丁或验证所有 CPU 指令集分支，具体适配覆盖待核对。后续适配仍须位于 third_party 之外。

原始需求与历史记录：

- [ ] **PD 原生构建前置：按 CPU 能力启用 GGUF IQK R4 加速及重排。**
  记录日期：2026-11-26。用户回传 `ggml-iqk.cpp` 的 AVX2 指令 `target specific option mismatch`；
  服务器 CPU 为 Xeon E5-2680 v2，Flags 包含 AVX、F16C，不含 AVX2、FMA；V100 的 `sm_70` 配置保持不变。
  实现：R4 内核及重排统一受 AVX2/FMA/F16C 编译能力保护，保留 MSVC `/arch:AVX2` 的能力约定；
  能力不足时不重排权重，普通 GGUF 类型沿用已有点积路径，Q8_0 保留原有点积计算入口；不强制添加高阶 CPU 指令参数。
  验证：已 Review 重排与计算入口的对应关系；7 种指令集配置的文本分支检查通过，已启用的 R4 内核函数体及 ARM 分支保持不变；
  GGUF 各 `.cpp` 在 AVX+F16C 配置下的 AVX2/FMA 专用指令名称检查、差异空白检查通过。
  未在本地编译，未执行模型或量化输出验证，不标记验收成功。
  下一步：服务器前台重新构建三个原生程序，验证普通 GGUF 点积回退及正式模型 PD/非 PD 推理。

</details>

<a id="pd-29"></a>

<details>
<summary>PD-29｜FlashInfer/CCCL 在 CUDA 12.6 的依赖构建</summary>

**验收对象**：CUDA 12.6、V100 上配置成功，依赖版本与头文件来源明确，
`fastllm_pd_core`、`fastllm_tp_generate`、`fastllm_moe_generate`、`fastllm_tp_worker` 四个目标编译通过。
正式模型、采样和注意力输出继续由既有模型验收事项覆盖，不以编译通过代替推理验收。

2026-11-27 服务器证据：FlashInfer `sampling.cuh` 报 `cuda::maximum`、`cuda::minimum` 不存在。
CUDA 12.6 默认配套 CCCL 2.5，当前 FlashInfer 的采样和快速除法路径要求更新接口。
FT 在 `cmake/fastllm_cccl.cmake`（CMake/Git）接入 CCCL v3.3.2 完整固定提交
`876867684f7fac130e0f5911236e0a92a970d4fd`，同时配置 CUB、Thrust、libcudacxx（CUDA C++），
保持第三方源码与 FT 推理调用原样。现有 Toolkit 已满足接口时复用，否则自动获取到构建目录；
支持离线指定同版本完整 checkout，拒绝版本不符、源码改动与降级。

本地仅完成固定版本、接口头文件与构建接入的静态 Review；未运行 CMake、编译或 GPU 测试。
CCCL 3.x 的 SM70 不在上游常规 CI 中，实际构建与推理结果须由服务器确认。
此前四项基础验收记录保持原有范围，不表示本次依赖升级已通过。
说明见 [CCCL 构建依赖](../tools/third_party/README.md#flashinfer-的-cccl-构建依赖2026-11-27)。

</details>

<a id="pd-30"></a>

<details>
<summary>PD-30｜FT Marlin MoE 的 SM70 编译保护</summary>

**验收对象**：CUDA 12.6、V100 上不再因 Marlin `dequant` 未声明而失败，
并完成 `fastllm_pd_core`、`fastllm_tp_generate`、`fastllm_moe_generate`、`fastllm_tp_worker` 构建。
该项只验构建兼容，不表示 V100 支持 Marlin MoE 或正式模型已通过验收。

2026-11-27 用户提供服务器证据：FT 的 `fastllm-moe-vllm-marlin.cu` 调用 `dequant` 时报未声明。
根因是解包接口仅在 SM75 及以上架构中声明，FT 累加辅助函数缺少对应编译条件。
修复位于 FT Marlin MoE 适配层（CUDA C++）：低架构编译不引用不可用接口，误入时触发设备异常；
主机侧 SM80 及以上的准入条件保持不变，受支持架构的原有计算体保持不变。
Marlin 头文件与 `third_party/` 未改；只做静态 Review、架构条件文本检查和差异检查，
未运行本地编译或 GPU 验收。此前 protocol、Router、IPC 的验收范围保持原样。

</details>

<a id="pd-31"></a>

<details>
<summary>PD-31｜连续 KV 的 CUDA 设备 UUID 查询兼容</summary>

**验收对象**：CUDA 12.6 下不再出现 `cudaDeviceGetUuid` 未声明错误，
并完成 `fastllm_pd_core`、`fastllm_tp_generate`、`fastllm_moe_generate`、`fastllm_tp_worker` 构建。
连续 KV 的实际设备对应关系和内容传输继续由 PD-09、PD-20、PD-22 的模型交接验收覆盖。

2026-11-27 用户提供服务器证据：`qwen3_layer.cu` 包含的 `pd_contiguous.cuh` 使用了未声明的 UUID 查询接口。
FT 连续 KV 适配层（CUDA C++）改用现有分页 KV 与 IPC 后端使用的 `cudaGetDeviceProperties`，
将设备属性中的 UUID 原始字节写入交接描述；16 字节设备标识格式保持不变。
设备查询先于登记和显存分配，查询失败不留下交接记录；无需新增 Driver API 或链接依赖。
已核对 CUDA 12.6 官方接口、对应设备标识格式及调用顺序，并完成静态 Review 与差异检查。
第三方源码未改；未在本地编译或运行 GPU 测试，不能据此宣称构建或连续 KV 验收成功。

</details>

<a id="pd-32"></a>

<details>
<summary>PD-32｜原生模型加载的固定权重配额修正</summary>

**验收对象**：正式普通 TP、Attention DP/EP 生成入口不再因默认固定的 8 GiB / 12 GiB
权重配额拒绝本卡空闲显存可容纳的模型；保留显式配额、单张量限制和真实显存不足拒绝。
这只覆盖模型加载，非 PD 生成基线和 PD 输出对照须继续分别验证。

2026-11-27 用户提供单卡 V100 32 GiB 的真实服务证据：Qwen1.5-MoE-A2.7B-Chat 在
`model.layers.6.mlp.experts.26.down_proj.weight` 触发 `Qwen3 device weight limit`。
证据目录：`test/distributed/results/20261127T030154Z_pd_deploy_d2ec060e/`，
原生日志位于 `full/20261127T030336Z_pd_f69c6a5b/0/`；退出码 1，未进入就绪状态。
调用链使用普通 TP 的 8 GiB 默认配额，先于 CUDA 空闲显存检查拒绝；该错误不能当作 GPU OOM。

实现边界：C++ ProcessGroup 默认权重配额改为 UINT64_MAX（不另设固定配额），
C++ MoE 生成器移除硬编码的 12 GiB 传参；C++ 权重加载器保留溢出、显式配额及源张量检查，
并通过 CUDA Runtime 校验本卡空闲显存。错误增加字节统计，不改 GPU 计算或 FP16 转换语义，
不改 Python 核心流程、第三方源码或既有显式限额测试。

本地仅做调用链、边界与错误路径的静态 Review 和差异检查，未编译、未执行 GPU 测试。
服务器须重编原生目标，先复验原失败的 TP1 完整模型加载，再检查 TP/EP 正常加载与既有
`exact_limits`、`above_limits`、`reject_source_cap`、`reject_device_cap` 等拒绝边界。
权重通过后还需实际生成，不能用健康检查替代非 PD 基线验收。

2026-11-27 用户回传修复合入、服务器重编后的健康响应：`instance=full0`、`role=full`、
`healthy=true`，启动身份为 `96e58929e1464a1bb7a3de1366ccc474`，
模型指纹为 `5be1d21e7fb5013084e38154dc0d6a0ec7a9146cc1dc78ef0c2658e73ee22027`。
按本次 GPU 0 / 普通 TP1 配置，原失败模型已经完成权重加载并开放健康接口；
这是用户服务器证据，本地未代跑。该结果仅确认当前完整服务加载，不代表 EP 加载、
显式配额拒绝、真实生成或 PD 对照通过；本次新运行目录与 Git 提交待补充。

</details>

<a id="pd-33"></a>

<details>
<summary>PD-33｜Pull 长短 Prompt 接收流程统一</summary>

**记录来源（2026-11-28）**：用户要求将已讨论的新 pull 实现策略记入功能清单，后续讨论。
方案见 [Pull 接收流程统一](../docs/pd_disaggregation/README.md#pull-unified-receive)。

- P 提供源 meta，Router 一次向 D 转交原始请求与该 meta；D 校验、准备目标空间并申请
  源 KV 读取占用，再按 KV 就绪情况发起拉取。
- 短 Prompt 在 Prefill 完成后批量拉取；长 Prompt 提前交接源 meta，随后按层就绪拉取，
  保留计算与传输重叠能力。meta 可用不能作为 KV 已就绪的依据。
- 一次转交仅指初始化交接，后续就绪和终态通知仍需保留；沿用既有完成判断、容量等待
  与在途保护规则，D 在数据及生成所需状态就绪后生成首个及后续输出 Token。

本次仅登记方案，未修改功能代码或扩展测试矩阵；既有 pull 验收继续保留原范围和结果。

</details>

<a id="pd-34"></a>

<details>
<summary>PD-34｜Router 同一服务 URL 更换实例身份时清理旧登记</summary>

**问题证据（2026-11-28，用户服务器回传）**：见 PD-V47 的
`20261128T051236Z_diagnose_6220c397/reference.health.json`；8001 上的旧 `full_ep2`
和新 `full_ep2_graph` 共用 8300 URL。新服务健康、旧记录不健康且保留旧 boot，
导致基线部署身份核查反复失败。该证据不表示模型计算失败。

**定位与职责**：C++ Router 探测新实例后按实例名注册并更新 URL→peer，注册表仅替换
同名记录；URL 不变而实例名变化时未移除旧名。Python 基线检查只是发现身份不一致，
不能通过跳过身份校验掩盖登记问题。

**新增复现（2026-11-29，用户服务器最终报告）**：S09-C06_d/C06_p通过真实同URL
实例替换分别复现旧登记`d0`/`p0`残留（缺少集合均为空），见第9步C组证据。
使用V66原生产物；整组已执行6/6，四项注册/注销通过，两项实例替换失败，
总/worker退出码均1，正常清理无强杀/残留。失败发生于旧登记集合校验，后续
绑定/缓存版本清理及替换后请求核查不能记为通过；不把未执行断言也当作已证实失败。
历史失败保留，不能由新注册/显式注销通过推断已修复。

**验收范围**：同一 URL 更名后，旧身份及关联路由绑定/缓存记录被正确清理，当前身份
按健康规则取得候选资格；旧身份不能继续分流，其他 URL 的登记不受影响。应通过正式
Router 注册/探测路径验证，不以临时重启后的正常状态代替修复验收。

**历史现场恢复（2026-11-28）**：当时只记录缺陷并提供 8001 Router 的恢复命令，未修改功能代码。
随后用户回传重启后仅剩当前健康实例，原 PD-V47 编排继续并验收成功；
原失败证据保留，现场恢复不等于本缺陷根治。

**修复实施（2026-11-29，用户授权）**：C++ Router 在相同 URL 的身份切换时，
按 Router→Registry 锁序清理旧登记、绑定、Worker 历史/缓存及 Router 缓存版本和回传历史；
同名换 boot 复用 Registry 原有替换逻辑。新实例负载/缓存快照有效后才累计健康成功，
丢弃并发探测的旧响应，旧实例迟到完成事件不再重新写入回传历史；旧租约按原身份释放。
新增 Python HTTP 桩控制回归15项（P/D各7项及1项旧D迟到完成事件），调用正式 C++ Router/Registry；
本地完成代码 Review；语法、用例清单、C06限定续验转换、补丁/范围核查4/4通过，
证据为`test/distributed/results/20261129T150750Z_pd34_static_2d604734`（退出码0，四格式报告）。
未编译、未运行15项原生控制回归或模型服务，静态核查不作为服务器验收。
**执行准备记录（2026-11-29，用户明确要求；结果见下文）**：用户确认修复已合并master，要求完整命令
同时包含新增15项控制回归和C组失败case。此前暂缓的15项现纳入本轮执行：服务器新建
独立目录编译PD核心，控制回归通过后再复验C06_d/C06_p，两类分别出报告，任一失败总退出码非零。
15项属于开发辅助回归，不新增到原28项验收矩阵；26项已通过范围不扩大重跑，
准备时两个C06失败项仍未验收，后续结果见下文，原FAIL报告不覆盖。命令在聊天中提供，不写入sh；
代理只做本地静态检查，尚未连接服务器或代为启动这17项。
完整命令的语法、用例清单、C06限定转换及原断言保持、补丁范围4项静态核查通过；
证据`test/distributed/results/20261129T153026Z_pd34_all_command_static_96c466a8`，退出码0；
未编译、未运行15项原生控制回归或两项真实服务复验。

<a id="pd-34-control"></a>

**服务器复验中间证据（2026-11-29，用户回传）**：目录
`test/distributed/results/20261129T154539Z_pd34_c06_retest_3fd9de53`。
新增15项控制回归均PASS，具体为P/D各7项及旧D迟到完成事件1项；该独立范围在主表
验收成功，不替代模型或KV验收。C组续验报告完成1/2项，仅列S09-C06_d PASS，
6请求/48 Token，按本项身份清理与请求范围标记成功；原C组D侧FAIL保留为历史。
当时未收到C06_p结果、整批最终清理或总退出码；用户读取exit_code时文件尚不存在。
汇总器将未完成报告标为FAIL，不能据这个中间标题认定C06_p已失败，也不能仅凭
缺少退出码断言进程仍存活；当时仅提供原目录进度、PID归属和最终结果的只读核查，不重复启动。
本段来源为用户服务器输出，非代理自行执行；编译/加载与控制子进程的独立退出码
未随本次文本回传，不补造。当前状态统一见主表。

**服务器最终验收证据（2026-11-29，用户回传；非代理执行）**：上述同一复验目录
总`exit_code=0`、`c06.exit_code=0`；`overall.json`为PASS，记录15项控制回归与2项C06，
C06报告`execution_complete=true`、完成2/2。S09-C06_d和S09-C06_p均PASS，
各6请求/48 Token，合计12请求/96 Token。结合此前逐项报告，15项控制回归全部通过；
它们独立于第9步约定的28项，不扩充该矩阵计数。此前26项成功结论保留，最终范围见主表。

服务器Git为`3cf08e88d989098f43d4f49fc4c63f8971050b93`；本轮新编译的
`build/_pd_core.so` SHA256为
`66dacfaf230bd24be3dad5d14c6a503e4e750b86ec664d48b08fb315e9db1f52`，
核心构建证据为同目录`pd34.build.json`。`artifact.build_manifest.json`另记录复用的
V66模型产物，运行参考Git为`cc678e5cc159b877377f4707a055601f61395133`。
CUDA12.6、sm70、V100 GPU0/1/2；TP1、pull、Eager、Prefix/回传关闭；D端场景为
P=GPU0、D=GPU1/2两个独立服务，P端场景为P=GPU0/1两个独立服务、D=GPU2。

最终`cleanup.json`记录26个PID，`forced=[]`、`remaining=[]`、`error=""`；
监护/测试/C06进程均已不存在或不可读，stderr为空，未生成全局执行或清理异常文件。
本轮验证真实管理接口、旧登记/绑定/历史/缓存版本索引清理、替换后请求及正常清理，
不代表非空KV目录、生成准确性或性能验收。原C组FAIL及本轮中间报告记录保留；
无需重跑本轮。代理本次只核对用户回传并更新记录，未在本地编译或执行原生/GPU测试。

</details>

<a id="pd-35"></a>

<details>
<summary>PD-35｜Pull 完整性校验与映射计算前移至读取占用之前</summary>

**记录来源（2026-11-28）**：用户要求将 Pull 图中 B 阶段前移到第 6 步之前的调整记入
PD 分离实现清单。调整方案见 [Pull 校验前移](../docs/pd_disaggregation/README.md#pull-validate-before-lease)，
当前状态统一在上方 [PD 分离总览](#pd-分离) 展示。本项与 PD-33 的接收接口统一分开验收。

**调整范围**：由 C++ 交接流程先完成源/目标元信息的完整性校验和映射计算，再申请 P 源 KV
读取占用；申请成功后才注册传输任务、发布就绪状态并提交拷贝。Python 仅承担接口适配和测试。
纯校验失败不得向 P 申请读取占用。占用后的提交失败、取消和在途保护仍保留原有收尾责任。

**验收范围与通过标准**：

- 非法源/目标 meta（身份或模型不一致、目标范围缺失/重复、源覆盖缺失）在申请占用前拒绝；
  记录实际控制调用顺序，确认未发送申请读取占用的请求、未注册任务、未提交 GPU 拷贝。
- 合法 meta 先完成校验和映射，再申请占用；只有申请成功且对应 KV 就绪才能提交拷贝。
  长 Prompt 仍按层就绪传输，不能把 meta 已有当成 KV 已算完。
- 占用申请拒绝或超时不提交拷贝；若 P 可能已经受理但响应丢失，仍须处理不确定结果并解除
  可能取得的占用。占用后发生提交失败或取消时，保留解除占用、消息补发及在途结束后回收。
- 重复请求保持幂等，不重复占用或提交，不恢复已取消请求；复验受影响的成功拉取与异常
  生命周期路径。如修改 Push 共用提交路径，补对应回归。不得仅凭原协议用例 PASS 判定此项成功。

本次仅记录需求与验收边界，未调整功能代码或流程图、未编译或运行测试；既有验收结果保持原范围。

</details>

<a id="pd-36"></a>

<details>
<summary>PD-36｜P→D 前缀命中免重复传输（push/pull）</summary>

**记录来源（2026-11-30）**：用户要求将“P 向 D 传输时，重叠的有效 KV 前缀不再传，
只传 D 缺少的部分”加入功能实现清单。功能范围见
[P→D 前缀命中免重复传输](../docs/pd_disaggregation/README.md#p-to-d-prefix-reuse)，
当前状态仅在 [PD 分离主表](#pd-分离) 维护。

**实现边界**：D 检查并保护选定副本的本地有效前缀，将命中范围绑定到本次交接；
push 由 P 跳过相应发送范围，pull 由 D 跳过相应读取范围。C++ 负责缓存匹配、
范围协商、映射与生命周期，CUDA C++ 执行必要的本地恢复及 GPU 拷贝，Python 仅做
配置、接口适配与测试。现有 D→P 回传的本地优先复用不能替代本项。

**验收范围与通过标准**：

- push/pull 分别覆盖缓存关闭、未命中、部分命中、全部命中、前缀分歧及页边界；
  核对真实目标副本、各 rank 的有效范围，拒绝身份不一致或无效的命中声明。
- 记录本次命中范围、传输映射及实际 GPU 拷贝字节；确认命中区域未被重复跨实例写入，
  缺失区域内容正确，全部所需 KV 可本地复用时无对应数据拷贝；不能仅看命中计数判通过。
- 经正式生成入口对照完整传输基线，按现行 exact → top5 → top5_near_tie 规则判定；
  短 Prompt 与长 Prompt 按层就绪均保持完整性及首 Token 生成条件。
- 验证命中缓存的占用保护、取消/失败/重复消息及资源释放，不提前淘汰或复用仍被访问的 KV。
  协议、GPU 传输、模型生成及生命周期的实际验证结果分别记录，不以局部 PASS 扩大验收。

本次仅登记需求与验收范围，未修改功能代码、未编译或运行测试；已有验收结果保持原范围。

</details>

<a id="pd-37"></a>

<details>
<summary>PD-37｜Mooncake KV 传输后端接入</summary>

**记录来源（2026-11-30）**：用户要求将 FT 与 Mooncake 的结合加入 PD 分离功能实现清单。
功能边界见 [Mooncake 后端扩展](../docs/pd_disaggregation/README.md#mooncake-backend)，
当前状态仅在 [PD 分离主表](#pd-分离) 维护。

**实现范围**：将 Mooncake Transfer Engine 作为统一 KV 交接 API 的可选后端，保留现有
CUDA IPC 路径。FT C++ 负责配置选择、内存登记、后端元信息适配、分片任务提交、完成汇总
及资源生命周期；Mooncake 负责实际数据搬运，CUDA C++ 负责必要的计算就绪同步与布局适配，
Python 仅用于启动配置、接口适配与测试。通过公开 API 接入，不修改 `third_party/`。

**验收范围与通过标准**：

- 明确记录所用 Mooncake 版本、传输协议和部署拓扑，分别核验 P→D push/pull、D→P pull；
  不支持的模式、设备或协议显式拒绝，不静默回退后宣称 Mooncake 路径通过。跨机范围单独验收，
  不改变现有单机阶段的验收结论。
- 保留请求/交接 ID、实例启动身份、模型与逻辑范围校验；按后端交换登记信息，不能把
  CUDA IPC 句柄直接作为跨机地址使用。支持不同 TP 分片及布局时须核验实际源/目标内容。
- 经正式交接入口证明真实数据经 Mooncake 搬运，记录提交量、完成量与字节数；提交成功
  不等于 KV 就绪。构建加载、协议、真实传输与模型生成分别登记验收结果；生成按现行
  exact → top5 → top5_near_tie 规则判定，既有 IPC 用例通过不能代替本后端验收。

本次仅登记功能需求；未接入依赖、未修改功能代码、未编译或运行测试。

</details>

<a id="pd-38"></a>

<details>
<summary>PD-38｜Mooncake 传输级重试与失败收尾</summary>

**记录来源（2026-11-30）**：随 PD-37 后端接入记录，单独验收底层传输可靠性。
当前状态仅在 [PD 分离主表](#pd-分离) 维护；Router 请求级重试仍归 PD-13。

**实现边界**：复用 Mooncake RDMA 后端对失败数据片段的有界重试；FT C++ 负责读取最终
完成/失败状态，并保护源/目标 KV。底层重试不以 HTTP 429/5xx 或客户端是否已有输出为条件，
不重新执行 Prefill；最终失败上报后，是否重新发起推理请求由 Router 的独立规则决定。
该能力不承诺实例重启后的 KV 断点续传。

**验收范围与通过标准**：

- 注入可恢复的真实传输故障，记录底层重试次数与最终结果，确认数据完整、没有重复完成通知，
  且不是通过 Router 新建请求尝试来代替传输重试；控制层模拟不能代替 RDMA 故障验收。
- 验证次数耗尽、传输超时及不可恢复错误：有界结束并上报失败，部分 KV 不得标为就绪或用于 Decode。
- 重试期间取消时停止后续提交；只有确认在途访问结束才能解除占用、注销内存或复用缓冲区。
  超时返回不等于实际传输结束，无法确认完成的资源须隔离，不能提前释放。
- 正常完成、失败、取消及迟到通知均只收尾一次；不与 Router 重试形成无界叠加，记录两层
  各自的尝试次数、时限和失败原因。各传输方向及实际部署范围分别记录，不扩大验收结论。

本次仅登记需求与验收边界；未实现传输重试适配、未编译或运行故障测试。

</details>

<a id="pd-39"></a>

<details>
<summary>PD-39｜PD 单副本多请求连续批处理</summary>

**记录来源（2026-12-01）**：用户要求将讨论的同副本多请求连续批处理纳入功能实现清单。
行为与语言职责见 [PD 单副本连续批处理](../docs/pd_disaggregation/README.md#pd-continuous-batching)，
当前状态仅在 [PD 分离主表](#pd-分离) 维护；多请求负载评分独立列为 PD-40。

**范围与现有边界**：P、D 均接入副本内逐轮批调度。当前原生执行适配只保存一个活动请求，
占用时其他请求等待，见 [pd_execution.cpp:190](../src/distributed/pd_execution.cpp#L190)。
本项补齐实际多请求批计算，不以多 DP 并行、HTTP 并发或只修改互斥条件代替。
普通 DP×TP 与 Attention DP/EP 分别适配、验收，后者保持组内共同轮次和通信顺序。
C++ 负责调度、逐请求 KV/采样/输出状态；CUDA C++ 负责正式批计算和同步；Python 仅作入口、
配置与测试适配。复用既有 Graph 和 KV 生命周期，新增批次形状的支持须独立验证。

**功能验收范围与通过标准**：

- 从正式 P/D 入口取得同一副本、同一模型计算轮次包含多个请求 ID 的证据；P 验证多请求
  Prefill 批次，D 验证多个 KV 已就绪请求合批 Decode，不能仅以同时提交请求判定通过。
- 批次逐轮更新：已有请求未全部结束时，容量允许的新请求可以加入；完成请求单独退出。
  准入受请求数、Token 预算与 KV 容量限制，容量不足时等待，释放后继续推进。
- push/pull 均保持每请求交接身份与 KV 就绪边界；取消、超时和抢占不破坏其他请求的 KV、
  采样状态或输出，不重复释放，不提前回收在途计算或传输仍访问的资源。
- 固定输入和逐请求生成配置，对照相应基线按 exact → top5 → top5_near_tie 接受；
  保留各请求原始输出与 WARNING。各后端、TP/DP 组合、Eager/Graph 和 Prefix 配置分别记录，
  未覆盖范围继续待验；既有 Attention 前缀/批次不变性问题不因此视为已修复。
- 既有验收记录保留原范围；性能另行测量验收，功能通过不等于吞吐或延迟收益已证实。

本次仅登记需求与验收范围，未修改执行器、未编译或运行模型测试。

</details>

<a id="pd-40"></a>

<details>
<summary>PD-40｜连续批处理下的 load 多请求统计与评分</summary>

**记录来源（2026-12-01）**：随 PD-39 记录；当前运行占用在
[pd_execution.cpp:176](../src/distributed/pd_execution.cpp#L176)仅按 0/1 计算。
当前状态仅在 [PD 分离主表](#pd-分离) 维护，本项与 [RT-01](#rt-01)实例内路由统一衔接。

**实现与验收范围**：C++ 维护各副本实际等待请求数、运行请求数和 KV 占用信息；
基础分按“等待数 + 运行数”计算，保留现有 KV 附加分结构，不能以是否忙碌代替运行请求数。
等待容量、等待传输、已就绪待调度和运行中等状态须明确统计归属；同一请求在等待/运行统计中
不重复计数，退出调度集合后及时更新，驻留的历史或待交接 KV 继续独立计入容量占用。

- 控制层分别核验运行数 0/1/多请求、等待数、KV 附加分、候选过滤与同分选择；
  单个副本运行 3 个请求时须记录为 3，不能仍计为 1。
- 随 PD-39 的正式服务验证加入、完成、取消和抢占恢复时的统计，以及负载变化后的
  实际副本选择；控制用例与真实合批集成证据分别登记，前者通过不代表后者通过。
- 不改变 Router 跨服务策略，不据此声明与 vLLM/SGLang 的评分公式完全相同。
  Python 只负责配置适配、测试编排和观测，不承担运行状态或评分的核心逻辑。

本次仅登记待办，未修改评分代码或执行测试；不能将既有 load 路由 PASS 作为多请求评分验收。

</details>

<a id="pd-41"></a>

<details>
<summary>PD-41｜普通 TP 副本 KV 容量、准入与释放统一管理</summary>

**记录来源（2026-12-01）**：用户讨论 DP4TP2 中两个 TP worker 对同一请求容量判断不同，
要求先记录统一管理的修改建议。设计及语言职责见
[普通 TP 副本 KV 统一管理](../docs/pd_disaggregation/README.md#tp-kv-coordination)，
当前状态仅在 [PD 分离主表](#pd-分离) 维护；本次只登记需求，不启动实现。

**范围与实施边界**：P、D 普通 DP×TP 每个副本独立管理容量，协调副本内所有 TP rank。
当前逐 worker 检查见 [pd_execution.cpp:217](../src/distributed/pd_execution.cpp#L217)，
仅改为取最小值不构成此项完成；复用已有整组命令与初始化/配置检查，补齐统一预算和收尾。
固定配置确认一致且建池成功；自动容量探测扩展按最小可承受容量建池，显式配置不能被静默缩减。
C++ 管理请求预算、准入预留、分配提交/回滚及幂等释放；CUDA C++ 保证实际 KV 操作和完成同步；
Python 仅负责配置、入口适配及测试。与 PD-39 的多请求调度衔接，不能用本项代替连续批处理验收。

**验收范围与通过标准**：

- 初始化与准入：TP 页大小/逻辑容量不一致不得正常接单；两个 rank 任一空间不足时，
  请求整体等待，恢复后再准入。检查与预算预留不可被并发请求穿透，增长预留及共享页不重复记账。
- 整组分配：所有 rank 准备成功后才允许本次计算或传输；注入单 rank 分配失败，核对其他
  rank 本次已分配资源和预留全部安全撤销，原有请求及缓存引用不受破坏。
- 释放与在途保护：一个 rank 释放延迟时不能提前归还整组预算；取消、超时、重复释放及
  迟到通知只收尾一次。在途计算/传输仍访问的 KV 保持占用，结束后才允许复用。
- 状态分歧与隔离：在同一操作确认点核对逻辑范围和占用，无法解释的分歧须报告并停止该副本
  新准入；不要求物理页编号或可淘汰前缀缓存一致，不把正常容量不足判作故障。其他 DP 副本独立运行。
- 保留等待取消、截止时间与超过总容量的拒绝行为；记录请求身份、操作及各 rank 的实际状态，
  核验释放后可继续接单。控制回归、真实 GPU 的 KV/资源验证和模型输出验证独立登记；
  push/pull、Prefix/Graph 与各并行配置按实际覆盖验收，生成沿用项目三级准确性规则。

既有通过项保留原验收范围；Attention DP/EP、自动探测扩展和性能收益按各自范围另验。
本次未修改功能代码、未编译或运行测试，不能以现有容量等待用例 PASS 代替本项验收。

</details>

<a id="pd-42"></a>

<details>
<summary>PD-42｜Router 请求模型名 HTTP 入口校验</summary>

**来源与范围（2026-12-01）**：用户要求实现“模型名不匹配就报错”。范围限定为现有
Router 的两个公开生成接口，在分词和路由前检查显式 `model`，流式/非流式行为一致；
不涉及多模型加载或路由。当前状态只在 [PD 分离主表](#pd-分离) 维护。

Python 实现既有 HTTP 适配层的字段校验和结构化错误响应，见
[router.py:68](../tools/fastllm_pytools/pd/router.py#L68)。名称必须等于当前模型标识，
否则返回 HTTP 404；空字符串或非字符串返回 400；省略或 `null` 使用当前模型。
拒绝路径不得进入分词或生成，流式请求不得提前返回 200/SSE。
部署标识与语言边界见 [功能说明](../docs/pd_disaggregation/README.md#router-request-model)。

**本次证据**：代理通过 `python3 test/distributed/pd/launch.py router_model` 在后台执行
独立 40 项 HTTP 适配回归，40/40 PASS、退出码 0。目录：
`test/distributed/results/20261201T095754Z_pd_router_model_10441c6c`。
归档包括 supervisor/test PID、完整命令、stdout/stderr、逐项响应、JSON/Markdown/CSV/XLSX
汇总及执行源码 SHA-256。两个公开接口各覆盖流式/非流式下的匹配、缺省、null、未知名称、
空字符串和四种错误类型，另覆盖直接 Token ID 输入的匹配、缺省、null 与未知名称。

测试使用真实 HTTP 与正式请求准备/响应代码；分词器、生成器和原生重试预算使用替身，
未加载 C++ 原生扩展、未运行 GPU 推理。本次未编译；原有 C++ 路由/GPU 验收保持各自范围。

</details>

<a id="pd-43"></a>

<details>
<summary>PD-43｜P 源 KV 释放：登记核对前移</summary>

**记录来源（2026-12-04）**：用户确认释放顺序应为“先核对 KV 登记 → 检查是否允许释放
→ 真正执行释放”，要求先记入功能实现清单。本次只记录需求，未修改功能代码、未编译或运行测试。
当前状态仅在 [PD 分离主表](#pd-分离) 维护；流程与语言职责见
[源 KV 释放顺序调整](../docs/pd_disaggregation/README.md#source-kv-release-order)。

**范围与实施边界**：以 D 结束读取后 P 释放源 KV 为入口，拆出无副作用的 KV 导出登记校验，
前移至释放条件检查之前；保留请求记录身份校验。不能把包含实际释放动作的整个接口前移，
也不能因身份正确就越过计算、读取和在途传输保护。校验与实际释放之间须保持登记一致，
保留必要的锁或执行前复核；无导出、已释放和重复通知仍须幂等处理。

**验收范围与通过标准**：

- 登记身份不匹配时先拒绝，不下发释放命令、不删除 KV 登记、不错误归还页占用。
- 登记匹配但仍有读取、计算或传输在途时，不执行释放；条件满足后才解除本次 KV 占用。
- 正常完成、取消、重复及迟到通知不引起提前释放、重复释放或影响其他请求；释放后新请求可继续运行。

既有生命周期验收保持原结论，本项顺序调整须另行验证。

</details>

设计说明、功能清单和四张框架图统一放在
[PD 分离设计与实现清单](../docs/pd_disaggregation/README.md)，本节继续维护待办内容与状态。

讨论边界（2026-11-25 已确认）：KV 重分片算法、meta/API 字段、内部结果流协议、
逐层传输与 CUDA Graph 的配合不再作为架构讨论待定项，具体细节留到编码阶段落实。
相关条目中的“后续补充”指实现阶段细化；保留既定功能要求及实际实现、验收状态。

<a id="doc-02"></a>

<details>
<summary>DOC-02｜TP 框架图与配套 README</summary>

2026-11-30 用户要求绘制 TP 框架图，放入 `docs` 并附 README。
交付入口为 [TP 框架说明](../docs/tp/README.md)，配图为
[可编辑 SVG](../docs/tp/images/tp_framework.svg)。

范围：以普通进程 TP 的稠密 Qwen3、DP=1 / TP=4 为示例，展示请求入口、C++ 协调器、
每卡 worker、权重与 KV 切分、层内两次 AllReduce、词表分片返回与采样；旁注区分线程
后端，并说明 KV 头复制、双卡自定义规约及图示适用边界。README 列出模块职责、
实现语言、调用边界和当前代码行号。

验证记录：图文与当前源码静态核对完成，47 个本地链接及源码行号目标有效，SVG XML、
标题与替代描述、无外部图片资源检查通过；完成文本宽度估算和差异空白检查。
未执行浏览器渲染检查、本地编译或 GPU 测试；本项仅验收文档，不改变 TP 功能、
准确性或性能验收状态。当前状态统一见主表 DOC-02。

</details>

<a id="doc-01"></a>

<details>
<summary>DOC-01｜PD 设计、功能清单与框架图整理｜验收成功</summary>

**当前状态（2026-11-27）**：实现：已实现；验证：已通过（文档检查）；验收：验收成功。
**下一步**：保留说明；功能验收单独跟踪。

本项验收仅限设计文档和图片整理，不代表 PD 功能验收。

原始需求与历史记录：

- [x] **PD 文档整理：统一设计、功能清单与框架图入口。**
  记录日期：2026-11-26。状态：验收成功（仅文档整理）。主文档迁移至
  [PD 分离设计与实现清单](../docs/pd_disaggregation/README.md)，四张最终版图片在其
  `images/` 子目录按章节引用；图 4 采用简化重绘版，旧版图片与生成记录归档保存。
  验证：22 个原有功能章节的要求保留，文件、图片与章节锚点链接检查通过；
  未编译、未运行推理测试，不改变各项 PD 功能的待实现与验收状态。

</details>

<a id="pd-06"></a>

<details>
<summary>PD-06｜PD 准确性判定规则</summary>

**本次范围（2026-11-28）**：仅调整既有输出比较及报告规则：
exact → top5 → top5_near_tie 逐级比较，任一通过即接受，未通过单项 WARNING，
后续等级 SKIP；三项均未通过才准确性整体 FAIL，不追加 numeric。
执行故障、证据缺失或未完成的比较不能伪造通过。

**范围纠正**：保留 `93d05383` 中的三级接受规则；撤销代理在 `c176e78d` 和 `17ec4c2e`
超范围增加的正式候选接口、普通 TP/Attention/Session/Router 改动、配套检查及后台构建工具。
代码恢复至这些扩展之前，不新增采集能力，不安排编译或服务重启；此前给出的构建命令作废。
用户已回传通过的 PD-E03 运行核查保持验收成功；PD-E04 仅保留撤回前版本的历史记录。

**既有验证证据**：QA-02 中 PD 专项 4/4 Python 回归通过；共享比较器使用已有完整输出与
候选进行三级判定，Token-only 入口 exact 不同时保留 WARNING，并明确说明候选证据缺失。
两条原生贪心证据按 Top5 接受仍列 PD-E02；不扩大为原采样或完整 PD-V62 通过。

**撤回验证（2026-11-28）**：功能源码与扩展前 `f5e036e1` 完全一致，净差异仅为本待办记录。
两份后台Python回归14/14、4/4通过，退出码均0；未编译、未运行GPU。四格式证据：
`test/distributed/results/20261128T141404Z_pd_rules_restore_test_generation_alignment_fa3019d4`、
`test/distributed/results/20261128T141404Z_pd_rules_restore_test_pd_generation_acceptance_b4fc6405`。


</details>

<a id="pd-07"></a>

<details>
<summary>PD-07｜普通 DP×TP / Attention DP/EP 四种组合</summary>

**验证证据（用户回传，2026-11-27）**：[PD-V06](#pd-v06)、[PD-V07](#pd-v07) 覆盖普通 TP1→TP1、pull/push、Graph/Prefix 关闭的真实模型生成。其他 Graph/Prefix 配置、并行规模及 Attention DP/EP 组合不在该范围内；当前状态及下一步见上方主表。

原始需求与历史记录：

- [ ] **PD 分离：支持普通 DP×TP 与 Attention DP/EP 的四种 P/D 组合。**
  实现：仅记录功能范围，尚未实现。验证：无该功能的验收结果。
  下一步：补充 P/D 角色划分、连接方式和四种组合的实施方案。

</details>

<a id="pd-08"></a>

<details>
<summary>PD-08｜Qwen2 MoE 普通进程 DP×TP｜部分验收</summary>

**验证证据（用户回传，2026-11-27）**：模型执行器构建、普通 TP1 完整服务基线及 [PD-V06](#pd-v06)、[PD-V07](#pd-v07) 的真实 Qwen2 MoE pull/push 生成对照通过；其他 DP/TP 规模与混合部署仍独立验证，当前状态及下一步见上方主表。

原始需求与历史记录：

- [ ] **PD 分离前置能力：支持 Qwen2 MoE 普通进程 DP×TP。**
  补齐未量化 Qwen2 MoE 的普通进程 TP 正式执行路径，并接入普通 DP 多副本流程；
  同一模型、同一份权重可分别通过普通 DP×TP 和 Attention DP/EP 执行，两种模式均可承担 P 或 D。
  复用已有加载、算子、KV 管理和调度能力，不能仅放开模型类型检查；模型执行与 PD 交接分别验收。
  记录日期：2026-11-24。实现：要求已确认，尚未实现。验证：无该普通 DP×TP 路径及混合 PD 的验收结果。
  下一步：补充模型接入与并行执行方案。功能定义见
  [Qwen2 MoE 普通进程 DP×TP 支持](../docs/pd_disaggregation/README.md#qwen2-moe-普通进程-dptp-支持)。

</details>

<a id="pd-09"></a>

<details>
<summary>PD-09｜KV 重分片、映射与布局对齐｜部分验收</summary>

**当前状态（2026-11-27）**：实现：已接入；验证：已通过（protocol / IPC 用例）；验收：部分验收。
**下一步**：补真实模型、布局复用与副本隔离验收。

**本次验证更新（用户确认）**：[PD-V02](#pd-v02) 的逻辑映射和 [PD-V04](#pd-v04) 的真实 GPU 内容检查均已通过；真实模型布局复用与完整部署验收继续保留。

原始需求与历史记录：

- [ ] **PD 分离：支持 KV 重分片、分片映射与布局对齐。** P/D 两端 KV 分布不同时，支持不同 TP 规模间的
  切分、合并和必要的复制；仅改变普通 DP 副本数量时，不要求按头重新切分。
  Router 选择 P、D 服务，路由或服务内部 DP 调度确定目标副本；独立 KV 交接模块负责
  源/目标 rank、KV 头或相应缓存分片、层与 Token 范围、读写位置及偏移的映射和实际传输。
  拓扑与布局不变时可复用握手生成的映射，每个请求仍须绑定自己的 KV 块号、有效范围和读写位置。
  例如 P 为 DP1×TP2、D 为普通 DP4×TP1：先从 D 的四个副本中选一个，再把 P 的两个 TP 分片
  汇集到该副本，执行 TP2→TP1 对齐，不将同一请求拆给四个独立 D 副本。
  允许各 P rank 直接传到目标对应区域，不强制先在 P 合并；推送与拉取复用同一映射能力。
  记录日期：2026-11-24。实现：职责分工及对齐要求已确认，尚未实现。
  验证：无 KV 重分片、目标副本隔离、内容与位置一致性的正确性和性能验收结果。
  下一步：补充源/目标布局适配、映射接口及传输方案。功能定义与示例见
  [分片映射与职责分工](../docs/pd_disaggregation/README.md#分片映射与职责分工)。

</details>

<a id="pd-10"></a>

<details>
<summary>PD-10｜Router 服务路由、P/D 配对｜部分验收</summary>

**当前状态（2026-11-27）**：实现：已接入；验证：已通过（Router 20/20）；验收：部分验收。
**下一步**：正式模型服务 P/D 配对联调。

**本次验证更新（用户确认）**：[PD-V03](#pd-v03) 已验证正式 Router 配合 HTTP 故障注入的重试边界；真实 P/D 模型服务配对尚需集成验收。

<a id="pd-step9-case-plan"></a>

**第9步主要用例筛选（2026-11-29，用户已确认范围）**：用户要求从每类中筛选主要场景，
并明确回复“ok就按照这个策略来”。本轮范围固定为 **28 个独立 case**，原先未执行的
101 项规划中其余 73 项暂缓，不自动接着展开。范围确认不等于测试通过。
沿用原编号以便追踪被保留的场景；不重新编号为另一套已通过用例。

2026-11-29 用户回传 A 组首次执行报告，证据见下文；当前状态以主表各项为准。
已交付的 inline 后台命令先用 1P+2D 验证 D 端七种策略，正常卸载后切换 2P+1D
验证 P 端 kv_aware。启动前核对 V109 归档、已有任务、端口、GPU 占用及产物身份，
保留公共锁与阶段防重。此次在 A02 就绪阶段停止，未执行后续部署切换。

<a id="s09-a01-d"></a>
<a id="s09-a02-d"></a>
<a id="s09-a03-d"></a>
<a id="s09-a05-d"></a>
<a id="s09-a13-d"></a>
<a id="s09-a14-d"></a>
<a id="s09-a15-d"></a>
<a id="s09-a11-p"></a>

**A 组续验确认（2026-11-29，用户服务器结果）**：用户明确回传
“第9步 A组剩余七策略续验: PASS”。按已交付命令的约定范围，确认 A02_d、A03_d、
A05_d、A13_d、A14_d、A15_d、A11_p 七项通过；原 A01_d 的通过保持有效。
范围为上述各策略的实际选路、完成请求、P/D交接身份、资源释放及本轮正常清理，
部署为普通 TP1、pull、Eager，kv_aware仅P端开启Prefix。未验生成准确性或性能。
本次仅收到续验PASS标题，详细运行目录、退出码文本和逐项计数未回传，不能编造；
这是用户确认，非代理自行运行。首次A02启动超时及原退出码保留，续验通过不等于
已证明首次超时发生于模型指纹计算。当前状态统一见主表；当时准备接续B组4项，
后续B组用户确认见下文。

**A 组首次服务器证据（2026-11-29，用户回传；非代理本地执行）**：
目录 `test/distributed/results/20261129T124243Z_pd_s09a_policies_2f224565`；
报告完成 2/8 项，A01_d PASS（4 请求、32 Token），A02_d FAIL（`Router未就绪`）。
A02 的就绪门槛是登记齐三个健康服务，等待上限 120 秒，位于本项生成请求之前；
该报告不能定位具体探测异常或启动阻塞。后六项未执行，不将整批 FAIL 覆盖 A01 成功。
用户随后回传诊断：总退出码及 worker 退出码均为 1，测试/监护进程均已退出；
三个模型服务退出码均为 143，两个 Router 均为 -15，`cleanup.json` 的 forced、
remaining 均为空且 error 为空。A02 未生成 observer 快照，stderr 只有与 A01 相同的
可选框架提示。故障范围缩小到 Router 初始化/观测线程建立之前附近，现有日志不能
定位具体阻塞语句；不将缺少快照直接认定为随机策略、GPU 通信或模型加载错误。
A01 最后周期快照仍有租约，不等同于请求结束后的快照；本项保存的完成/释放断言
和 PASS 保留。`execution_complete=false` 表示本批没有全部完成，原进程已结束。

**续验命令与本地检查记录**：原命令每个 Router 启动均重新读取完整权重计算指纹；这是真实
重复开销，但尚无线程栈证明它就是本次超时原因。已交付剩余 7 项（6D＋P kv_aware）
inline 后台命令：复用当前模型服务按正式入口计算且三端一致的模型指纹，启动前再次
核对各端 role/model/boot/健康，保留实际选路与请求/释放断言；增加启动阶段、HTTP
健康响应/异常、失败时服务状态与线程栈。沿用防重、产物摘要、端口/GPU 空闲检查、
正常清理和四格式报告，新建续验目录，不覆盖原 FAIL 或重跑 A01。
本地仅完成语法与纯 Python 替身检查，日志位于
`test/distributed/results/20261129T130138Z_pd_s09a_resume_static_35ae5c9e`，退出码 0；
本地未修改功能代码、未编译/加载原生或运行 GPU。随后用户确认服务器续验PASS，见上文。

使用当前 GPU0/1/2，普通 TP1、pull 基础配置，顺序采用 1P+2D、2P+1D 两种部署。
每个 P/D 都是独立服务。2026-11-29 源码核对发现 D 的普通 KV 接收/Decode 路径
不发布用于 kv_aware 正向选择的真实前缀缓存；用户明确选择“kv_aware 改验 P，其余
7 项验 D”。因此只将 S09-A11_d 改为 S09-A11_p，并在该项开启 P Prefix 以取得
实际缓存页/发布记录，其余七项双端 Prefix 关闭。总数仍为 28，不把 P 端结果扩大为
D 端 kv_aware 验收；D 端正向缓存选路仍未覆盖，后续另行明确实现与验收范围。

| 分组 | 本轮保留的独立 case | 数量 | 通过范围 |
| --- | --- | --- | --- |
| A 策略分发 | A01、A02、A03、A05、A13、A14、A15 为 `_d`，A11 为 `_p` | 8 | 八种策略各一条核心实际分发路径；kv_aware 仅验 P |
| B 不健康目标排除 | B01、B07，各展开 `_p` / `_d` | 4 | round_robin 和 sticky_least_loaded 排除不健康目标 |
| C 注册与身份变更 | C01、C03、C06，各展开 `_p` / `_d` | 6 | 新注册可选、注销停止分流、同 URL 更换实例后旧身份清理 |
| D 健康摘除与恢复 | D04、D05，各展开 `_p` / `_d` | 4 | 连续失败达到阈值后摘除；连续成功达到阈值后恢复 |
| E 会话绑定 | E02、E04，各展开 `_p` / `_d` | 4 | TTL 到期后重新选择；故障改绑后原服务恢复不强制迁回 |
| F 配置生效 | F01、F05 | 2 | 默认策略；P/D 显式使用不同策略 |
| 合计 | 完整名称统一加 `S09-` 前缀 | 28 | 本轮精简范围；执行证据见下文各项记录，当前状态见主表 |

- A 组八项分别验证：轮询顺序；随机分发目标合法；二选一按有效负载选择；
  cache_aware 优先高前缀匹配；kv_aware 根据真实缓存记录选择；一致性哈希稳定
  映射；rendezvous 哈希稳定映射；sticky 新会话按活跃会话数选择。
  随机策略不以少量请求的均匀比例作为通过门槛；不把请求次数统计当作性能结果。
  命令通过正式 C++ Registry 进行选路，只读保存选择前状态；不注入假负载/缓存。
  二选一用实际后台生成形成负载差；kv_aware 核对 P 原生缓存页、健康发布目录和
  真实选路；哈希用覆盖两服务的固定会话键核对目标与重复稳定性。所有请求保存实际
  输出 Token，核对 P/D 请求/交接身份、完成及释放。本地仅完成语法与纯 Python
  替身检查，未编译、未加载原生产物或运行模型/GPU；该检查不计作八项实服务验收。
- B 组保留普通轮询和带绑定的 sticky 两条代表路径，既检查健康候选过滤，也检查
  旧绑定不能绕过健康过滤；剩余六种策略的不健康场景分别暂缓，不据此宣称已覆盖。
- C03 同时核查注销对象的绑定/缓存清理，这是该注销操作的预期结果；C06 保留已知
  PD-34 问题的真实实例替换场景，不以重启 Router 代替旧登记清理。重复注册、显式
  重新注册、同实例仅 boot 变化分别暂缓。
- D04/D05 默认失败阈值为 3、恢复阈值为 2，检查达到阈值前后的候选资格和实际
  新请求去向，故障侧 P/D 分别执行并核对另一侧健康状态隔离。健康变化由真实周期
  探测触发，不能用直接修改注册表代替；恢复用例也须观察不健康期间继续探测。
- E02 检查闲置到期清除并重新选择；E04 先形成有效绑定、故障后改绑，再恢复原服务，
  核查不强制迁回。准备步骤不另计重复请求；结果只覆盖这两个绑定场景。
- F01 核查未指定策略时 P/D 都采用 cache_aware；F05 使用公共策略 random、
  显式 P=round_robin、D=cache_aware，在 2P+1D 布局核查配置覆盖与 P 实际轮询。
  D 多候选的 cache_aware 行为由 A05 独立验证；不宣称 P 端八策略全部通过。

<a id="s09-b01-d"></a>
<a id="s09-b07-d"></a>
<a id="s09-b01-p"></a>
<a id="s09-b07-p"></a>

**B组验收记录（2026-11-29，用户服务器结果）**：用户明确回传
“第9步 B组不健康服务排除: PASS”。按已交付命令的约定范围，确认B01_d、B07_d、
B01_p、B07_p四项通过：轮询及sticky两种策略在P/D侧排除不健康目标，含旧会话
不再选择故障目标、实际请求完成、P/D交接身份、资源释放及本轮正常清理。
本次仅收到PASS标题，详细运行目录、退出码文本和逐项计数未回传，不补造；
这是用户确认，非代理自行运行。当前状态见主表，不重复启动已通过的B组。

**B组执行准备记录（2026-11-29，用户明确要求执行不健康服务排除4项）**：此前提供完整
inline 后台命令，由用户在服务器执行。读取A组七项续验PASS归档，核对完整七项、
退出码、正常清理及执行代码摘要；复用已验收的启动、产物/GPU/端口检查和正常卸载
逻辑。新增代码限Python测试编排与只读观测，不改生产路由或第三方代码。
顺序采用GPU0 P＋GPU1/2两个D，以及GPU0/1两个P＋GPU2 D；普通TP1、pull、Eager，
Prefix和回传均关闭。每个部署上分别启动轮询、sticky两个独立Router，保留真实
请求完成和旧会话绑定证据后，只停止本轮创建的同一个目标服务，再由正式周期健康
探测标为不健康；不调用注销、不直接设置健康状态、不重启Router来替代过滤验证。
每项6次257 Token输入、8 Token输出，共24请求/192 Token；分别核对选路前健康
状态、故障服务登记仍在、旧会话不选故障目标、实际P/D请求/交接身份、完成与释放。
共享故障准备不合并四项验收结果；逐项报告并在失败时保留已执行部分和非零退出码。
本轮不覆盖阈值边界、恢复、准确性或性能；这些范围不因B组通过而自动完成。
阶段防重与公共锁、独立目录、PID/命令/日志/退出码、MD/CSV/JSON/XLSX报告均保留。
本地完成语法、4条正常流程及12种错误证据拒绝、6项启动器检查，日志在
`test/distributed/results/20261129T132459Z_pd_s09b_static_1457b160`，退出码0；
均为纯Python替身，未编译、加载原生或运行GPU，不计为上述4项服务器验收。

<a id="s09-c01-d"></a>
<a id="s09-c03-d"></a>
<a id="s09-c06-d"></a>
<a id="s09-c01-p"></a>
<a id="s09-c03-p"></a>
<a id="s09-c06-p"></a>

**C组执行准备（2026-11-29，用户明确选择注册与注销6项）**：准备时B组结果尚未回传，
后续用户已确认B组PASS，见上文；C组独立复用A组已通过归档，公共锁及现场进程、
GPU/端口检查防止与B或其他PD任务重叠。完整inline后台命令已准备，未代跑服务器。
顺序使用GPU0 P＋GPU1/2 D、GPU0/1 P＋GPU2 D，普通TP1、pull、Eager、Prefix/回传
关闭。C01先仅登记一个目标，再调用正式注册接口并验证新增目标实际接单；C03先
建立真实sticky绑定和请求历史，再调用注销接口，旧服务仍在线，验证停止分流及
登记、绑定、历史、缓存版本索引清理；不把空目录检查称为非空真实KV缓存清理。
C06保持同一个Router进程及boot，停止本轮旧目标服务，在原URL/GPU以新instance/boot
启动替换服务，由正常周期探测发现；检查旧身份及关联记录消失、新实例实际接单。
不通过显式注销旧对象或重启Router绕开PD-34；既有版本可能复现此缺陷，必须保留FAIL。
各项单独报告；在该项Router正常清理后可继续独立用例，任一FAIL令总退出码非零；
清理异常则停止后续部署。完整通过时共34次257→8 Token请求，失败时保留已执行部分。
保持原归档、独立运行目录、PID/命令/日志/退出码与MD/CSV/JSON/XLSX报告。
本地仅完成语法、6条正常流程及10种管理/身份错误拒绝、6项启动器检查，日志在
`test/distributed/results/20261129T134551Z_pd_s09c_static_fcbe38b0`，退出码0；
均为纯Python替身，未修改功能代码、未编译/加载原生或运行GPU，不计作服务器验收。

**C组中间报告（2026-11-29，用户服务器回传）**：目录
`test/distributed/results/20261129T135014Z_pd_s09c_registration_2bc84e46`。
报告已执行3/6：C01_d PASS（5请求/40 Token）、C03_d PASS（6请求/48 Token），
两项按原范围验收成功；C06_d FAIL，原因为`登记集合不符，残留=['d0']，缺少=[]`，
与PD-34已记录问题一致。原生产物仍为V66，摘要为
`05fceeae2d9b037661445d6e97b8256478744654395d3ffe915c71aaa937fe6c`。
当时用户读取时exit_code尚不存在、execution_complete=false，不能认定整组已结束，
也不能把总标题FAIL解释为前两项失败；当时P端三项、最终清理和退出码待回传。
后续最终结果见下文。以上均来自用户报告，非代理执行。

**C组最终结果核查准备（2026-11-29）**：A/B/D/E/F已确认通过，用户同意先核查
C组原目录的最终报告。已提供只读命令，读取总/worker退出码、6项报告、失败栈、
cleanup和日志，并核对原PID是否仍属于该目录；新建核查记录目录保存输出。
核查前缺的是最终回传，不能据此认定测试未结束；该命令不重跑、启动或终止服务。
随后用户回传最终结果如下。

**C组原批次最终记录（2026-11-29，用户服务器回传；修复前历史）**：原任务
`test/distributed/results/20261129T135014Z_pd_s09c_registration_2bc84e46`已结束，
总退出码与worker退出码均1，`execution_complete=true`，六项全部执行。
C01_d/C01_p分别PASS、5请求/40 Token，C03_d/C03_p分别PASS、6请求/48 Token；
四项在主表验收成功。C06_d/C06_p分别FAIL，旧登记`d0`/`p0`残留、缺少集合为空。
两项在替换后等待10秒的登记集合核查失败，后续替换后生成及其余清理断言未通过验收，
不为这两项补造请求总数。原FAIL与退出码保留，问题归属PD-34。
`cleanup.json`的forced/remaining为空、error为空；所有保存PID的进程均已不存在，
没有全局执行或清理异常栈，根stderr为空。因此这是两项功能失败，非后台任务未结束。
只读证据目录`test/distributed/results/20261129T145318Z_pd_s09c_final_status_3b59da6a/read_status.txt`。
当时只核查并记录用户报告，未修改功能代码、未本地编译或重跑；随后修复同URL
身份替换并用新产物复验C06两端，最终证据见[PD-34](#pd-34)。原失败归档保持不变，
已通过项保持原范围成功，当前状态统一见主表。

<a id="s09-d04-d"></a>
<a id="s09-d05-d"></a>
<a id="s09-d04-p"></a>
<a id="s09-d05-p"></a>

**D组验收记录（2026-11-29，用户服务器结果）**：用户明确回传
“第9步 D组健康摘除与恢复: PASS”。按已交付命令的约定范围，确认D04_d、D05_d、
D04_p、D05_p四项通过：正式周期探测连续失败3次摘除、连续成功2次恢复，包含
阈值前后状态、恢复后实际接单、P/D交接身份、资源释放及本轮正常清理。
本次仅收到PASS标题，详细运行目录、退出码文本和逐项计数未回传，不补造；
这是用户确认，非代理自行运行。当前状态见主表，不重复启动已通过的D组。
该结果不覆盖C组同URL实例替换、生成准确性或性能。

**D组执行准备记录（2026-11-29，用户明确选择健康摘除与恢复4项）**：此前提供完整inline
后台命令，由用户在服务器执行；复用B组PASS归档、产物/源码摘要、GPU/端口/PID检查和正常卸载逻辑；
公共锁及已有任务检查防止与C组重叠，不要求C06实例替换缺陷先通过。
P/D分别在1P+2D、2P+1D部署验证，普通TP1、pull、Eager，Prefix/回传关闭。
只对本轮创建且已排空的目标HTTP父进程用pidfd发送SIGSTOP/SIGCONT，保留模型、
实例和boot；正式周期健康探测保持运行。探测间隔15秒、超时3秒，阈值仍采用默认
连续失败3次/成功2次。只读记录正式health_result调用前后状态，不注入健康计数。
D04检查失败1/2次仍健康、第3次摘除，随后真实请求去另一健康目标；D05观察摘除后
第4次失败以确认继续探测，恢复进程后首个成功仍不接单，第2个成功恢复且实际接单。
逐项核对登记身份、其他服务健康隔离、Router身份、实际P/D请求/交接、完成及释放；
异常路径先恢复被暂停进程，再正常清理。每端D04四请求、D05五请求，总18次257→8
Token请求；共享故障准备不合并四项报告，不覆盖生成准确性、性能或实例替换。
独立目录及PID/命令/日志/退出码、MD/CSV/JSON/XLSX报告保留，失败返回非零。
本地完成语法及34项纯Python替身检查，证据
`test/distributed/results/20261129T140701Z_pd_s09d_static_a805789d`，退出码0；
未编译/加载原生或执行GPU，未代跑服务器；该检查不计作上述四项服务器验收。

<a id="s09-e02-d"></a>
<a id="s09-e04-d"></a>
<a id="s09-e02-p"></a>
<a id="s09-e04-p"></a>

**E组验收记录（2026-11-29，用户服务器结果）**：用户明确回传
“第9步 E组会话绑定: PASS”。按已交付命令的约定范围，确认E02_d、E04_d、
E02_p、E04_p四项通过：真实TTL到期后的重新选择，以及故障改绑后原实例恢复
不强制迁回，包含实际请求、绑定/身份、P/D交接、资源释放及本轮正常清理。
本次仅收到PASS标题，详细运行目录、退出码文本和逐项计数未回传，不补造；
这是用户确认，非代理自行运行。当前状态见主表，不重复启动已通过的E组。
该结果不代表C组实例替换、F组配置、生成准确性或性能验收完成。

**E组执行准备记录（2026-11-29，接续已通过的D组）**：此前提供完整inline后台命令，由用户在服务器执行；复用
D组PASS归档、原生产物及来源摘要、正式请求/释放核查和正常卸载流程；公共锁与
已有任务、GPU/端口检查防止重叠启动。本地未代跑服务器，不重跑已验收A/B/D组。
P/D分别采用2P+1D、1P+2D，GPU0/1/2、普通TP1、pull、Eager，Prefix/回传关闭。
E02在独立sticky Router配置30秒TTL，先两次同会话请求验证绑定，等待真实时间
过期，再两次请求验证重新选择另一健康服务、建立新绑定及保持；保存选路前后
完整绑定、单调时钟和实际期限，核查期限符合配置。E04使用另一个Router，TTL7200秒，
只暂停/恢复本轮空闲HTTP父进程；周期探测摘除后旧会话实际改绑，原实例恢复后
旧会话仍留在改绑目标，新会话可去恢复服务，并再次确认旧会话不迁回。
不直接修改绑定/健康状态，不替换时钟，不通过重启Router实现过期或故障改绑。
每端E02四请求、E04七请求，合计22次257→8 Token请求；核对真实P/D请求与交接ID、
完成/释放、服务与Router身份，异常路径先恢复被暂停服务再清理。各项分别报告，
任一FAIL返回非零；独立目录保存PID、命令、日志、退出码与MD/CSV/JSON/XLSX。
本地语法及23项纯Python替身检查通过，证据目录
`test/distributed/results/20261129T142912Z_pd_s09e_static_e8dc56eb`，退出码0；
未修改生产逻辑、未编译/加载原生或执行GPU，此结果不计为服务器四项验收。
本批不含生成准确性、性能、C组实例替换或F组配置覆盖。

<a id="s09-f01"></a>
<a id="s09-f05"></a>

**F组验收记录（2026-11-29，用户服务器结果）**：用户明确回传
“第9步 F组配置生效: PASS”。按已交付命令的约定范围，确认F01、F05两项通过：
正式CLI默认P/D cache_aware，以及公共random被P round_robin/D cache_aware分别覆盖，
包含实际生效配置、P端分发、真实P/D请求与交接身份、完成/释放及本轮正常清理。
本次仅收到PASS标题，详细运行目录、退出码文本和逐项计数未回传，不补造；
这是用户确认，非代理自行运行。当前状态见主表，不重复启动已通过的F组。
D端为单候选，本项不扩大为D多候选策略行为或其他配置矩阵验收；C组未决事项保留。

**F组执行准备记录（2026-11-29，用户要求给出下一组）**：此前提供完整inline后台命令，由用户在服务器执行；独立复用
D组PASS归档；准备时E组结果尚未回传，后续用户已确认E组PASS，见上文。公共锁及已有任务、
GPU/端口检查防止与E或其他PD任务重叠，阶段目录防止重复提交。
两项均为GPU0/1两个独立P、GPU2一个D，TP1、pull、Eager、Prefix/回传关闭。
通过正式CLI解析器及run_router调用链创建实际Registry/Router，观测子类仅记录
选路/健康证据，serve包装仅保存实际配置与只读快照，再调用正式HTTP服务入口；
不手写策略传递替代被测CLI逻辑。复用已核验的服务模型指纹作为正式部署参数。
F01省略三个策略参数，核对默认P/D cache_aware，4次相同输入验证P端唯一高前缀
历史匹配目标持续接单；F05指定公共random、P round_robin、D cache_aware，
核对解析及生效策略，4次请求验证P0/P1轮询。D只有一个候选，检查配置及实际请求，
不扩大为D多候选cache_aware新验收；其行为已有A05独立证据。
每项分别保存命令行、解析结果、实际配置、选路和P/D请求/交接身份、完成及释放；
正常停止Router与本轮模型服务，完整通过共8次257→8 Token请求。后台独立目录
记录PID、命令、日志、退出码，生成MD/CSV/JSON/XLSX，任一FAIL返回非零。
本地正式Python配置入口配合替身及启动门槛25项通过，证据
`test/distributed/results/20261129T144140Z_pd_s09f_static_5a49d1fa`，退出码0；
未修改功能代码、未编译/加载原生或执行GPU，不计作服务器两项验收。
首次本地替身将JSON数组保留为tuple导致核查失败，修正替身的JSON序列化后通过；
原静态失败目录`test/distributed/results/20261129T144116Z_pd_s09f_static_d041dc93`保留。
本轮不包含准确性、性能、E组结果判定或C组实例替换修复。

原规划中暂缓的其余 73 项随 A11 换端相应调整：A 组 24 项（其他端的策略覆盖及策略边界）、B 组
12 项（其他策略的不健康过滤）、C 组 6 项（其他注册/启动身份场景）、D 组 16 项
（错误分类、计数重置、忙碌/无候选等独立场景）、E 组 4 项（绑定保持与改绑独立
用例）、F 组 11 项（单侧覆盖、阈值及健康参数配置）。健康探测路径配置缺口也留在
暂缓范围；不能将精简验收等同全部服务管理能力通过。

本轮可按六组独立测试，每组按展开数不超过 50 个 case；重复请求和准备步骤不另计。
实际执行前仍须检查已有任务，后台记录独立运行目录、PID、完整命令、日志与退出码，
依正式 Router 选路、服务身份、请求完成/释放及结构化报告判断。保留失败证据。
不交叉展开 push、TP2、DP/EP、Graph/Prefix，不包含 full 模式以及第10～13步测试。

原始需求与历史记录：

- [ ] **PD 分离：建立 Router/Proxy 服务级路由，支持 P/D 配对与交接协调。**
  统一入口管理多个独立推理服务；非 PD 场景选择一个完整推理服务，PD 场景分别选择 P、D
  并协调 Prefill→Decode 交接。Router 的八种服务级策略按下项要求推进，默认 `cache_aware`
  及相关配置项对齐 vLLM Router，与 FT 实例内部的轮询、前缀匹配、`load` 策略体系分开。
  P、D 内部继续按[实例内部请求路由统一](#实例内部请求路由统一)要求推进，复用请求排队、
  Batch 组织、计算调度和组内同步流程；入口路由不替代内部调度。
  路由与结果输出共用统一入口，KV 数据由独立交接模块在 P/D 之间直接传输。
  记录日期：2026-11-24。实现：要求已确认，尚未实现。验证：无该功能的验收结果。
  下一步：补充入口接口、P/D 配对和交接协调方案。功能定义见
  [Router/Proxy 与现有调度复用](../docs/pd_disaggregation/README.md#routerproxy-与现有调度复用)。

</details>

<a id="pd-11"></a>

<details>
<summary>PD-11｜服务注册与健康检查｜部分验收</summary>

**验证证据（用户确认，2026-11-27）**：[PD-V02](#pd-v02) 已通过连续失败/恢复阈值与旧启动实例隔离用例；不据此扩展为全部周期探测和配置矩阵通过。当前状态及下一步统一见上方主表。

2026-11-27 用户回传正式 Router `http://127.0.0.1:8001/health`：已识别
`full0`（`http://127.0.0.1:8300`、`role=full`），`healthy=true`、`inflight=0`。
服务启动身份 `96e58929e1464a1bb7a3de1366ccc474`、模型指纹
`5be1d21e7fb5013084e38154dc0d6a0ec7a9146cc1dc78ef0c2658e73ee22027` 与前次完整服务就绪证据一致。
该证据只确认 Router 已监听、已识别完整服务且当前健康；不替代生成、P/D 配对、
故障恢复或全部周期探测验收。本地未代跑，新 Router 运行目录及 Git 提交待补充。

原始需求与历史记录：

- [ ] **PD 分离：Router 服务健康检查对齐 vLLM Router。** 对已注册 P、D 服务分别维护健康状态，
  默认每 60 秒向 `/health` 发送 HTTP GET，单次探测超时 5 秒；HTTP 2xx 为成功，
  非 2xx、连接错误或超时为失败。连续失败 3 次标记不健康，停止分配新请求；仍保留注册记录
  并继续周期探测，连续成功 2 次恢复健康候选资格。成功清零连续失败计数，失败清零连续成功计数。
  对齐配置项 `--health-check-endpoint`、`--health-check-interval-secs`、
  `--health-check-timeout-secs`、`--health-failure-threshold`、`--health-success-threshold`，
  默认值分别为 `/health`、60、5、3、2，均可显式覆盖。
  所有服务级策略及会话绑定都排除不健康目标；忙碌与健康分开判断，健康检查暂时停止分流
  与显式注销分开。已在途请求及传输遵循既定收尾规则，不因健康标记变化直接回收资源。
  健康恢复不强制迁回已改绑会话，会话闲置超时另按策略管理。
  记录日期：2026-11-25。实现：规则已确认，尚未实现。
  验证：无默认配置、配置覆盖、探测结果分类、连续计数重置、P/D 状态隔离、
  不健康期间持续探测、停止分流及恢复的验收结果。
  下一步：接入服务健康端点、周期探测和路由候选池更新。功能定义及参考见
  [Router 服务健康检查](../docs/pd_disaggregation/README.md#router-服务健康检查)。

</details>

<a id="pd-12"></a>

<details>
<summary>PD-12｜八种服务级 Router 策略｜部分验收</summary>

**当前状态（2026-11-27）**：实现：已接入；验证：已通过（八策略基本用例）；验收：部分验收。
**下一步**：核对完整策略语义及 P/D 独立配置。

protocol 的八项只检查基本选取和释放；不代表所有策略行为、公平性或负载性能已验证。

**本次验证更新（用户确认）**：[PD-V02](#pd-v02) 中八种策略的基本选取与重复释放用例已通过；完整策略语义及配置矩阵继续单列验收。

原始需求与历史记录：

- [ ] **PD 分离：支持八种服务级 Router 策略，允许 P/D 分别配置。**
  支持 `round_robin`、`random`、`power_of_two`、`cache_aware`、`kv_aware`、
  `consistent_hash`、`sticky_least_loaded`、`rendezvous_hash`；P、D 可使用相同或不同策略。
  `cache_aware` 根据历史分发记录估计前缀匹配，`kv_aware` 根据服务的 KV 缓存事件维护记录；
  两者结合负载选择目标。`sticky_least_loaded` 按活跃会话数分配新会话并保持绑定，
  不将活跃会话数混同于未完成请求数；哈希策略的哈希值不是负载分数。
  **默认策略与相关命令行配置对齐 vLLM Router。** `--policy` 默认 `cache_aware`；
  `--prefill-policy`、`--decode-policy` 未指定时分别继承 `--policy`，显式指定时仅覆盖对应一端。
  `--cache-threshold` 默认 `0.3`，`--balance-abs-threshold` 默认 `64`，
  `--balance-rel-threshold` 默认 `1.5`，均支持显式配置。
  `cache_aware` 在 P、D 各自健康候选池中按 Router 维护的未完成请求数取最大、最小负载；
  差值严格大于 64 且最大值严格大于最小值的 1.5 倍时，才判定明显失衡。
  **`cache_aware` 明确按三种情况处理：** ①未明显失衡且最高前缀匹配比例超过阈值，选择前缀匹配最多的服务；
  ②未明显失衡且最高前缀匹配比例未超过阈值，属于匹配不足，选择最低负载服务；
  ③负载明显失衡，不论前缀匹配比例多高，优先选择最低负载服务。
  先判断明显失衡，再判断前缀匹配；默认最高匹配比例恰好为 30% 时属于匹配不足，
  用户修改阈值后按配置值判断。规则表见
  [cache_aware 三种情况的选择规则](../docs/pd_disaggregation/README.md#cache_aware-三种情况的选择规则)。
  服务级默认策略与实例内部默认 `load` 分开。
  更新日期：2026-11-24。实现：八种策略、默认配置及三种情况的处理要求已确认，尚未实现。
  验证：无策略、默认值、P/D 显式覆盖、三种情况及阈值边界的验收结果。
  下一步：补充配置接入、负载统计、其他策略评分及会话生命周期方案。功能定义见
  [Router 策略支持](../docs/pd_disaggregation/README.md#router-策略支持)。

</details>

<a id="pd-13"></a>

<details>
<summary>PD-13｜有条件的请求级重试｜部分验收</summary>

**验证更新（2026-12-01，用户服务器回传）**：S12-06在TP1/Eager/push下通过真实故障
有界重试与旧尝试通知隔离；S12-02/04通过流式输出后不重试拼接。成功输出均exact，
证据见[第12步完成报告](#pd-step12-core-plan)。其他超时与完整截止时间边界仍待验证，
当前状态和剩余范围统一见主表。

**历史验证（2026-11-27用户确认）**：[PD-V03](#pd-v03) 的 20 项重试边界已通过，包括允许/禁止重试、部分输出、取消和已响应边界；不代表全部真实服务故障矩阵完成。

原始需求与历史记录：

- [ ] **PD 分离：对齐 SGLang Router，支持有条件的请求级重试。**
  最大尝试次数可配置且包含首次执行，默认 1（关闭自动重试）；允许连接/传输错误、超时、
  熔断拒绝、HTTP 5xx 和 429 触发重试，其余 4xx、成功响应及已取消/断连请求不重试。
  仅在入口尚未向客户端发出响应时重试；流式 2xx 响应头发出后关闭自动重试，即使未发 Token。
  次数、总时限及候选实例条件须同时满足；所有尝试与带抖动的指数退避共享总截止时间，
  单次超时和退避参数可配置，退避默认基值 50 毫秒、上限 2000 毫秒。
  排除失败的一端后重新选择 P/D；调用方指定请求 ID 时排除原配对两端，新配对使用新交接编号，
  旧交接消息不得更新新尝试。不承诺 KV 分块或实例重启后的断点续传；旧在途传输结束后才回收。
  记录日期：2026-11-24。实现：要求已确认，尚未实现。验证：无请求重试及停止边界的验收结果。
  下一步：补充配置、错误上报、实例排除与交接状态接口。功能定义和参考见
  [Router/Proxy 有条件请求重试](../docs/pd_disaggregation/README.md#routerproxy-有条件请求重试)。

</details>

<a id="pd-14"></a>

<details>
<summary>PD-14｜P/D 容量背压与排队｜未验收</summary>

**当前状态（2026-11-27）**：实现：部分实现；验证：待验证；验收：未验收。
**下一步**：补并发、容量不足与解除等待场景。

已有排队与容量处理路径；完整压力、取消、恢复和两类执行后端覆盖尚未确认。

原始需求与历史记录：

- [ ] **PD 分离：支持 P/D 路由与背压。** 综合 P 端计算压力、前缀命中、D 端 KV
  承接能力和传输积压选择实例；P 端采用本地 KV 容量背压：待交接及在途仍被访问的 KV
  按生命周期计入 P 的占用，新请求当前计算所需 KV 块申请失败时，在 P 内部调度等待队列排队。
  空间可用后，由 P 调度器按既有策略重新尝试分配，成功后再开算；推送、拉取与逐层传输共用此规则。
  等待仍受取消、超时约束；在途传输实际结束后才能解除相应占用，不能覆盖仍被使用的 KV。
  单个请求的通知与接收空间分配时机按下文 vLLM NIXL 拉取、推送要求对齐，
  不统一要求 D 预留成功后 P 才开算。D 内部调度与 KV 池管理器负责实际分配，
  Router 的容量信息不能替代分配结果；两种模式都只能向已准备好的接收空间传输。
  D 的新请求准入保留下项已确认的增长预算；缓存淘汰与运行时恢复按 vLLM V1 对齐。
  已路由到 D 的新请求容量不足时，
  **统一在 D 内部的调度等待队列排队，等待分配 KV 接收空间，推送与拉取共用此规则。**
  Router 的入口限流与排队另行管理，按总积压另设暂停、恢复阈值后续讨论，不作为 P 容量背压的前置条件。
  更新日期：2026-11-25。实现：P 端容量背压与 P/D 分别排队原则已确认，尚未实现。
  验证：无待交接 KV 占用、P 容量不足时等待、空间可用后推进及在途占用保护的验收结果；
  普通 DP 的现有负载路由不能代替此项。下一步：接入 P 占用统计与调度队列，补充路由负载指标、
  排队限额与超时配置。功能定义见
  [P 端 KV 容量背压与排队](../docs/pd_disaggregation/README.md#p-端-kv-容量背压与排队)。

</details>

<a id="pd-15"></a>

<details>
<summary>PD-15｜D 端增长预算、抢占与恢复｜部分验收</summary>

**当前状态（2026-11-27）**：实现：部分实现；验证：已通过（增长预算单元用例）；验收：部分验收。
**下一步**：验证默认 512、配置覆盖与本地重算。

已有准入与 D 本地恢复路径；预算、抢占、采样状态及输出连续性仍需真实模型压力验证。

**本次验证更新（用户确认）**：[PD-V02](#pd-v02) 的容量增长预算与占用保护用例已通过；默认 512、配置覆盖、并发压力及 D 本地恢复仍需专项验收。

原始需求与历史记录：

- [ ] **PD 分离：D 端保留 512 Token 准入预算，运行时恢复对齐 vLLM V1。**
  接收新 KV 前先扣除已接纳请求的增长预算，再判断新请求完整接收空间及其自身增长额度
  是否能容纳。支持 `--num-reserved-decode-tokens`，默认每个活跃请求 512 Token，可配置。
  统计覆盖运行中、已接收待执行及已占用接收空间的在途请求，避免重复计数；增长预算
  属于准入额度，不要求提前物理分配全部增长页面，Prompt KV 的接收页面仍须实际分配。
  预算不足时新请求统一在 D 的调度等待队列等待，不登记不可用位置、不提交传输；
  可分配容量变化后，由 D 调度器重新检查增长预算及接收需求，分配成功后再推进传输。
  已算完的 P 按生命周期保留源 KV，并通过本地 KV 容量检查与调度排队限制后续开算。
  推送与拉取共用此规则，交接时序仍按 vLLM NIXL 对齐。
  512 Token 是此前借鉴 SGLang 确认的增长预算，不是输出上限，也不标为 vLLM V1 默认值。
  缓存淘汰、运行时抢占及恢复按下文[通用 KV 容量管理](#通用-kv-容量管理)要求对齐 vLLM V1：
  先按 LRU 淘汰无有效占用的缓存，仍不足时抢占部分运行请求，保留请求状态并重新排队；
  D 恢复时在本地重算缺失 KV，再继续生成，不要求备份到 CPU。已在途读写结束后才解除相关占用。
  更新日期：2026-11-25。实现：准入预算保留，回收与恢复规则已调整，尚未实现。
  验证：无默认值与配置覆盖、并发准入、增长保护、容量不足时统一排队、容量恢复后推进
  及抢占重算恢复的验收结果。
  下一步：补充预算与页面换算、队列衔接、本地重算与状态保持方案；功能定义和参考见
  [D 端容量准入与 Decode 增长预算](../docs/pd_disaggregation/README.md#d-端容量准入与-decode-增长预算)。

</details>

<a id="pd-step11-core-plan"></a>
<a id="s11-01"></a>
<a id="s11-02"></a>
<a id="s11-03"></a>
<a id="s11-04"></a>
<a id="s11-05"></a>
<a id="s11-06"></a>
<a id="s11-07"></a>
<a id="s11-08"></a>

<details>
<summary>第11步核心用例建议（2026-11-30）</summary>

用户先要求筛选，随后要求全部8项可执行命令；主表S11-01～S11-08范围已明确。
以下按时间记录原始失败、命令准备、中间快照及最终回传；历史“待验/未执行”仅适用于当时阶段，当前状态见主表。
第11步完整inline后台命令已由用户启动，首次中间结果见下段；第10步原任务及S10-07/08复验均已结束，不能重复启动。
2026-11-30用户已回传两项复验PASS；原观测失败及修正时序见第10步记录。
**服务器诊断与命令修正（2026-11-30，非代理服务器运行）**：
原目录`test/distributed/results/20261130T024729Z_pd_s11_core_5fe7f1a0`，
只读诊断目录`test/distributed/results/20261130T025809Z_pd_s11_read_diag_c5dc830d`。
当时总退出码尚无，S11-01子退出码及worker退出码均1，失败位于hold_d中的warm_history请求；
P记录admitted=false、manifest=false，D无请求，两端waits为空，尚未进入容量测试。
S11-01清理forced/remaining均空、error为空；S11-02测试及模型服务仍运行，03～08未创建。
旧观测文件因该项已结束而过期，不能据此认定为第10步同一故障；Router可选框架提示也不构成503根因证据。

静态核查确认代理提供的观测Backend只转发submit/query/retire/close，遗漏正式配对Snapshot
必需的topology调用；该缺陷会使配对失败，与未准入/未到D的现场一致。原错误正文未保留内部异常细节，
修正后的实际503消失及容量行为仍待服务器复验。修正只补齐原生拓扑接口转发，不绕过拓扑检查。
S11-08另采用已用于第10步的等待顺序：前序层由正式CUDA完成事件排空后才等待末层，
新增排空凭据；原5秒快照/2秒未完成查询、页池压力、租约、输出及清理断言保留。

已提供完整inline续验命令（执行结果见下段）：核验旧归档摘要，复制到独立目录；
若旧批次仍运行，仅通过pidfd暂停原监护调度，当前用例继续自然收尾，清理完整后结束旧监护；
身份不符或超时则恢复原监护并退出，不直接终止模型进程。公共PD锁释放且无其他任务后，
保留完整PASS并引用原证据，仅执行失败/未完成项；新失败停止后续调度，不覆盖原报告。
本地Review与7项Python语法/替身检查PASS，目录
`test/distributed/results/20261130T030917Z_pd_s11_resume_static_729b3116`；
未编译、未加载原生、未执行GPU，不计入8项服务器验收。
**修正后续验结果（2026-11-30用户回传，非代理运行）**：
`test/distributed/results/20261130T031354Z_pd_s11_resume_fixed_48cc6760`总退出码1，
完成1/8、execution_complete=false；S11-01为“输出比较未通过；缺少候选证据不能放行”。
控制器按失败即停规则停止后续，本次未执行S11-02～08；原批次最终状态及是否保留PASS需查selection/停止记录。
按命令执行顺序，已越过原503、容量等待/恢复与原服务停机路径，进入冷计算对照后的输出汇总；
仍须核查保存的容量轨迹、逐请求comparison及cleanup，当前不能将S11-01整体或容量验收标成功。
本命令仅保存Token ID；exact不同时单项WARNING，Top5/near-tie因缺候选记NOT_RUN，
整体因验收证据不完整FAIL，并非三个等级均已执行失败。没有恢复numeric或改变三级接受规则。
下一步仅只读提取两组comparison、首差窗口、请求配置、已保存容量等待/恢复证据及清理状态；
不重跑、不启动其他用例，尚未定位生成差异根因。
**输出与容量证据核对（2026-11-30用户回传，非代理运行）**：
诊断目录`test/distributed/results/20261130T033631Z_pd_s11_alignment_diag_52199e15`。
旧编排已在S11-05自然结束并清理后停止，selection.reuse为空；本轮只执行S11-01即停止，
控制器/worker PID均已不存在。旧批次03～05的具体失败原因未在本诊断列出，不能补写成同一故障。

S11-01的D历史实际占12/16页，目标257输入+默认512增长预算需7页、当时仅余4页；
等待期间D未发布manifest，P保留257 Token导出。7次容量采样显示可用页从4恢复16，
等待0.309秒后正常结束；目标完整生成640 Token，无服务错误，P/D活动/等待均归零。
最终D有896 Token、无读者的新历史，占7页是配置允许的保留；P/D/full正常卸载均PASS、
KV在卸载后归零，cleanup无强杀/残留/错误。这些证据验证了该次容量等待/恢复与生命周期，
不证明KV逐元素一致，也不替代整体输出验收。

两组对照：warm_history为1473输入/64输出，exact PASS；target为257输入/640输出，
双方长度640且完成，前370个输出相同，第371个PD=151643、full=14880，640个位置中268处不同。
参数temperature=0、top_k=0、top_p=1、eos_token_ids=[]、seed=20261130；
exact WARNING，Top5/near-tie NOT_RUN，响应只含Token ID等字段，无候选或分数。
不能据此将差异归因于容量损坏、随机采样或浮点近同分，也不能缩短输出绕过第371项。

下一步范围收窄为这一条目标请求的生成证据：在实际PD压力/恢复路径及同输入对照中补采真实候选，
保留257/640、原压力条件、配置及三级接受规则。当前正式HTTP拒绝logprobs，普通TP的PD step
只返回选中Token；现有完整生成trace的8M logits上限也不足覆盖该640步请求，
不能仅加HTTP参数或开启现有trace就承诺补齐。此前只读核查只记录上述缺口，未启动复验。
**候选补齐准备（2026-11-30用户要求继续）**：普通TP C++协调器增加默认关闭的内部
`trace_top5`，在PD step与完整生成采样后记录实际同一步Top5原始分数、词表大小及
全词表FP64归一化项，不改变采样/RNG、KV或GPU算子。Python新增有界候选校验入口，
复用原三级规则；完整记录各步并只在首个分歧的共同历史比较候选，不执行numeric。
测试适配层核对HTTP实际输出、请求/交接身份、每步输入、原请求参数及词表，拒绝错配或缺失。

已准备独立后台inline命令，只复验S11-01（必要预热及同输入对照包含在本项内），
保留257输入/640输出、默认512预算、16页KV池、等待/恢复/释放/正常卸载断言。
在新结果目录复制两份源码并应用内嵌补丁，复用V66的原链接输入与GPU worker，
仅编译新的CPU协调器；不修改服务器Git、仓库源码、旧产物或历史FAIL。
构建与单项验收分别生成MD/CSV/JSON/XLSX报告；公共锁、任务身份、GPU占用和
源码/产物摘要前检仍保留，已有本阶段目录不得重复启动。新目录为`*_pd_s11_top5_????????`。

本地代码Review与三批独立后台验证通过：旧三级规则34项、新候选校验14项、命令/包装器9项。
目录分别为`test/distributed/results/20261130T061301Z_pd_test_generation_alignment_eb35a084`、
`test/distributed/results/20261130T061301Z_pd_test_generation_top5_1e25b547`、
`test/distributed/results/20261130T061301Z_pd_pd_s11_top5_static_53597f80`。
只执行纯Python、AST、补丁与替身检查，未编译、未加载原生或运行GPU；服务器编译及
候选复验尚未执行，原FAIL与已验证的容量证据均保留，不重复跑整批。
采集实现已推送`sk`：`7521e591`；验收记录为`2522069b`。用户随后要求完整可执行命令，
命令补齐旧/新服务器源码兼容：仅接受原摘要或上述已审阅摘要；从固定历史Git对象准备
原文并在新结果目录应用补丁。运行时差异检查只额外接受摘要匹配的新比较器/测试文件，
不跳过其他检查，不自动pull、合并、改服务器源码或重跑已完成阶段。
本地11项命令/包装器/版本检查通过，目录
`test/distributed/results/20261130T062131Z_pd_s11_top5_command_static_1c00612f`；
内含最新完整`server_command.txt`，未编译、未运行原生/GPU，服务器复验状态未变。
**命令交付纠正**：上述本地校验后，聊天中编码块生成错误；用户执行在Base64解码处报
`Incorrect padding`，按命令顺序尚未创建运行目录、编译或启动PD。撤回编码版聊天命令，
不能通过补`=`绕过；历史S11-01状态不变。替换为完整明文命令，固定读取已推送提交的源码，
对象缺失时优先aria2下载并验证摘要；旧/新工作区摘要检查、公共锁、原压力/输出/清理断言保留。
明文命令本地15项纯Python/AST/替身检查PASS，目录
`test/distributed/results/20261130T063339Z_pd_s11_top5_plain_static_a27acde0`；
未编译、未加载原生/GPU，服务器尚未回传候选复验结果。
**当前执行入口（用户已同步服务器master）**：直接使用当前master工作区的协调器源码与
比较器，逐文件核对已审阅摘要；撤换上述固定Git对象/下载源码方式。后台在新结果目录
编译CPU协调器，成功后仅复验S11-01；原257/640、容量条件、资源断言与防重复检查保留。
12项纯Python/AST/替身检查PASS，归档
`test/distributed/results/20261130T064712Z_pd_s11_top5_master_static_d7641bbb`；
未在本地编译或运行原生/GPU，服务器编译与候选复验仍待回传，不增加服务器测试case。
用户已启动`test/distributed/results/20261130T065047Z_pd_s11_top5_5f943198`；06:58:27
中间回传无总退出码及汇总，stderr为空；GPU0约30GiB/利用率0%，GPU2约30GiB/91%。
GPU活动不能证明具体阶段或持续推进，不据此判通过或死锁；下一步只读查看编译退出码、
已记录候选步数、服务观测及进程状态，不重启或重复提交。尚无最终结果。
07:01:46～07:01:57用户回传两次只读采样：编译/链接退出码均0，监护14663、测试14684仍在；
D候选两请求分别64/640步，HTTP均done=true、error为空，D记录complete/released=true。
D观测龄163.7→173.7秒，full0尚无候选，总退出码与失败traceback尚无。
PD生成已经完成；尚不能证明正常停机或对照服务就绪。下一步核查actual.stopped、full0启动/
ready/请求标记及对应日志，区分停机、端口等待、对照加载或生成；不重跑、不终止。
**候选复验最终回传（2026-11-30，用户服务器执行，非代理运行）**：
`test/distributed/results/20261130T065047Z_pd_s11_top5_5f943198`总退出码0，
报告`第11步S11-01候选采集复验: PASS`，execution_complete=true、1/1 PASS、stderr为空。
保留原257输入/640输出与真实容量压力，预热和目标均按三级规则逐请求接受；
accepted_by为`exact,top5`，1408输出Token为PD与完整服务对照合计，不是单条请求输出长度。
汇总仅列接受等级集合，不能据此改写每条请求的具体等级、首差位置或宣称本次全部exact；
Top5接受保留先前exact WARNING，后续等级SKIP，不执行numeric；旧FAIL报告原样保留。
本轮服务器Git为`c699d28ee8b518cb27bed1399fa449ab2bf7ff6e`，新协调器位于该目录
`native/fastllm_tp_generate`，SHA256为`02c4b882472b984149ffd851a4c198f3b6fdc488b77a97a06b87de503b9eb459`；
源码SHA256为`f888288818de535be69c2beda778c85e1d8cace600433bbb07bc1ebeb7c12b6c`，
复用V66 GPU worker；编译/链接退出码0已在此前中间回传确认。
S11-01按约定范围验收成功；第11步8项核心用例还余S11-02～08七项，本轮未执行。
建议接续S11-02：P待交接KV积压形成背压并在空间释放后恢复。启动前核查已有任务与空闲，
可校验摘要后复用本轮产物；不重跑S11-01，也不把这次通过扩为完整第11步或性能结果。
**剩余七项统一续验命令（2026-11-30用户要求）**：S11-02～08合成一条明文inline后台
命令，按编号串行、每项独立部署/清理，失败或清理异常立即停止后续；不新增服务器case。
新目录`*_pd_s11_remaining_????????`，校验并复用上述S11-01新协调器与原GPU worker，
S11-03只读引用S11-01默认预算证据；S11-08沿用修正后的末层真实CUDA等待，仅服务器
编译该项辅助库。公共锁、已有任务、GPU空闲、归档及产物摘要检查保留。
贪心请求沿用已验候选比较器；S11-07保留temperature=0.8、top_k=20、seed=20261130，
独立测试适配校验实际采样输出及原始Top5，复用同一三级接受函数，不强套贪心最大值检查。
若分歧Token缺少near-tie所需的自身分数，记录证据不足FAIL/NOT_RUN，不编造分数或放行。
新增阶段日志与每30秒只读进度输出；每项生成报告，总报告在结束/失败时汇总，均保留四种格式。
本地22项展开后的纯Python/AST/替身检查PASS，归档
`test/distributed/results/20261130T071615Z_pd_s11_remaining_static_e4c4a9ca`，
完整命令见其中`server_command.txt`；本地未编译、未加载原生/GPU，准备时七项尚未启动。
**七项续验中间进度（2026-11-30用户回传，07:42:43 UTC）**：任务目录
`test/distributed/results/20261130T072040Z_pd_s11_remaining_ef34bf58`。
控制器显示completed=1/7，07:31:43开始S11-03；按已审阅的失败即停/清理检查顺序，
S11-02已通过控制器检查，但本次未直接回传其子报告，接受等级与细节待核对。
S11-03从启动到第一次生成约7～7.5分钟，其中P启动约3分钟、D约3～4分钟；
07:41:13前预热64与目标640输出均完成，07:42:43完整对照服务尚在加载。
该项已运行660.3秒，暂无总退出码/汇总，stderr为空；当前证据显示服务启动耗时，
不能认定卡死或整批通过。每项独立串行启动P/D、清理后再启动完整对照，重复加载
开销较大；保留当前任务继续，不重启、不缩减原压力/输出断言，S11-04～08尚未启动。
**七项续验最终回传（2026-11-30用户服务器执行，非代理运行）**：同目录总退出码1，
报告执行4/7、execution_complete=false；S11-02 PASS/exact（130输出Token）、
S11-03 PASS/exact,top5（1408输出Token）、S11-04 PASS/exact（144输出Token），
输出数量均含完整服务对照；前三项按约定范围验收成功，保留候选接受的exact WARNING。
S11-05报`RuntimeError: 没有容量截止时间错误证据`，控制器按失败即停规则退出，
S11-06～08未执行；结合此前S11-01，第11步已通过4/8，失败1项、未执行3项。
失败位于P目标请求已结束并检查released后，断言错误文本包含deadline/timeout处；
尚未执行占用请求正常排空、恢复请求与完整输出对照，不能把本项直接改为PASS。
源码存在Router超时清理触发取消与P容量等待自身到期两条退出路径，当前报告未包含
实际P错误/等待结束记录，暂不能判定功能问题或测试断言过窄。下一步只读提取
S11-05请求响应、容量等待/最终观测与cleanup；保留已通过01～04，不重复启动原批次。
**S11-05定位与四项续验准备（2026-11-30用户诊断回传）**：诊断目录
`test/distributed/results/20261130T081824Z_pd_s11_05_timeout_diag_49c44d3c`。
目标385输入需要4页，P空闲2/16页；容量等待从3099686.087549206至3099698.011193982，
共11.923644776秒。HTTP返回503、正文`timed out`、无输出Token；P记录
`InterruptedError: cancelled waiting for KV capacity`，released=true、manifest/prefill_done=false，
最终active=null、waiters=0；cleanup无强杀、残留或错误。此处是Router请求到期后取消
P等待的路径，原测试只查P错误的deadline/timeout字样而误拒绝。BrokenPipe发生于
上游超时关闭连接后P回写错误，不是该case断言的触发点；D占用请求最终观测早于
完整清理，不将该快照中的released=false解释成已证实泄漏或已证实请求释放。
原FAIL保留，仍缺正常排空占用、恢复请求及输出对照，不直接重判S11-05通过。
已准备`*_pd_s11_timeout_resume_????????`明文后台命令，仅05～08串行、失败即停；
复制并核对原归档到新结果目录，复用已验协调器/worker/core，无需Git更新或重编主程序，
08仍按原计划在服务器编译CUDA等待辅助库。仅修正05错误归因及补充请求/容量截止时间观测，
06～08压力、恢复、采样及生成三级比较逻辑保持原样；01～04仅引用已通过报告。
05要求真实2/16空闲页不足4页、占用请求仍有效、目标不产生输出/Prefill且释放，
以及12秒请求截止时间附近退出；允许原生KV截止错误或Router超时后容量等待取消。
普通取消、其他RPC错误、过早取消及缺少时间证据仍FAIL；时间容差为提前0.5秒、
容量退出延后5秒、HTTP响应延后10秒（包含取消清理），另核查队列/活动归零及后续恢复。
本地18项纯Python证据替身/AST检查PASS，归档
`test/distributed/results/20261130T082438Z_pd_s11_timeout_static_94b515e3`，完整命令为
其中`server_command.txt`。未本地编译、未加载原生/GPU，未启动服务器续验；不计入服务器用例数。
**续验启动校验修正（2026-11-30用户回传）**：上述明文命令在第46行
`待修正命令不是已核查版本`退出。前序原归档自身摘要校验已通过，失败的是代理写入的
三份本地生成脚本固定文本摘要；发生在创建新运行目录与Popen之前，本次未启动续验。
本地Python为3.10.12，服务器为3.12；生成脚本不宜直接以本地unparse后的字节摘要
锁定跨环境版本。具体差异文件尚未回传，不能据此断言只有格式差异或服务器代码被修改。
旧启动命令撤回。替换命令继续核对原归档自有摘要，并额外核对三份脚本的完整规范化AST摘要；
仅忽略空type_params兼容字段以及源文本格式/注释差异，所有实际语法节点、常量和逻辑保留。
修改测试也改为按AST节点匹配且要求唯一，避免依赖Python版本的括号/引号格式。
实质结构不符仍在启动前停止并打印具体文件及实际摘要，不自动接受未知版本；测试范围与
超时证明不变，仅05～08。新命令静态/证据替身检查22/22 PASS，归档于
`test/distributed/results/20261130T083316Z_pd_s11_timeout_ast_static_e8b81fc7/server_command.txt`。
本地只运行Python3.10下的AST/替身检查（含模拟空type_params字段），未运行Python3.12、
未编译、未执行原生/GPU；服务器新命令尚未启动，原FAIL与已通过01～04均保留。
**第二次启动校验退出（2026-11-30用户回传）**：AST版本命令第64行仍退出，
提示run.py语法结构不符，实际摘要
`8dffafee55c3161326396eeb3d7965620d65c3362087c2ae7a4cb0be192d32c1`，
本地期望为`2e68680e6899b31760c8940b57955224a9265a07fcfded68b8355a7bd78aaa7b`。
原归档自身校验已通过，但与本地副本的实际差异尚不明确；不能继续推断只是格式，
也不能根据该摘要直接放行。撤回第二版启动命令，两次均未创建新运行目录或启动GPU任务。
下一步只读提取原run.py、observe.py、controller.py及source.json完整带行号内容与摘要，
一次核对全部待修改脚本后再适配；01～04验收成功保持，05恢复及输出对照、06～08待验。
**实际服务器原文核对完成（2026-11-30用户回传）**：附件
`2dd6b904-3ab0-4a73-918f-4e7660de002c`包含完整source.json/run.py/observe.py/controller.py，
逐行恢复并匹配用户回传的文件SHA256；另确认已有`*_pd_s11_timeout_resume_*`目录为无。
原文副本与逐文件diff保存在
`test/distributed/results/20261130T084700Z_pd_s11_received_sources_8f8aaaab`，仅本地读取审阅，未执行。
实际run.py摘要为`e5ded9987bb9260d77d84151a90cd18748ac65c21cd6ca71fea82d050a886224`；
observe.py为`4d3de01538783e8ecccba6d977820333be99a008ad4dc7015ad6ae2aa5807dc7`；
controller.py与原本地副本逐字一致。run.py唯一AST差异是第392行：服务器直接调用
`evidence('final_actual')`，本地为`final = evidence('final_actual')`；final无后续读取，
调用及保存证据不变。其余run.py差异和全部observe.py差异均为格式，observe.py完整AST一致。
此前两次启动失败源于代理误用不同本地生成副本锁定服务器归档，不据此认定服务器功能异常。
已按逐字核验后的三份实收原文设置摘要，保留归档自校验并使用AST唯一节点修改；
不再用本地副本摘要推定服务器版本。范围仍为05～08，超时证明及原恢复/比较要求不变。
21项本地纯Python/AST/启动器替身检查PASS，包括实际原文转换、完整启动准备、
公共锁继承、PID/命令/日志、归档自校验、防重与拒绝被修改原文；Popen为替身，未启动GPU。
最新完整明文命令：
`test/distributed/results/20261130T085017Z_pd_s11_received_resume_static_c3d175f3/server_command.txt`。
本地未编译、未运行原生/GPU或Python3.12，命令准备时服务器最新续验尚未启动，原FAIL与01～04通过保留。
**四项续验结果回传（2026-11-30用户服务器执行）**：
`test/distributed/results/20261130T085528Z_pd_s11_timeout_resume_3ab32da3`总退出码1，
完成1/4、execution_complete=false；S11-05报`TypeError: 'NoneType' object is not subscriptable`，
06～08未执行。总stderr仅给出controller.py第119行因子项FAIL停止调度的异常栈，
未包含子任务实际空值访问位置；不能据此认定超时证明已通过、恢复已执行或GPU/KV存在故障。
下一步只读采集S11-05/failure.traceback.txt、阶段日志、保存证据与cleanup；不重跑，
不修改原报告。01～04继续验收成功，本轮没有新增通过项；清理结果待该批次证据核对。
**记录回收异常定位及修正准备（2026-11-30用户诊断回传）**：同任务诊断
`null_diag_20261130T100801Z_4f7d73a0.log`确认：run.py第396行在恢复请求完成后再次
访问超时请求记录，record返回None而触发TypeError。正式服务按released、expires_at及
传输结束条件删除过期记录（当前src/distributed/pd_service.cpp第109～116行）；
末次观测只剩占用/恢复记录，旧超时等待历史仍在，符合该清理语义。
该轮超时HTTP持续12.009秒，真实容量等待11.907秒、需4页而空闲2/16页；
capacity_timeout.proof及对应evidence已写入，之后占用请求完成1 Token、恢复完成8 Token，
但尚未执行最终资源检查和冷计算输出比较，仍不判本项通过。cleanup无强杀、残留或错误，
监护及测试PID均已退出，无需停止或重复提交旧任务。
新命令仅续验05～08，新建`*_pd_s11_record_resume_????????`目录，按回传三份文件摘要
核对原归档；保留原FAIL和01～04。05允许请求记录在释放后正常回收，但必须复核保存的
超时证明、恢复请求释放、P/D空闲及16页归还；原生目标日志仅允许容量usage和结束end，
拒绝迟到计算/分配、身份改变或候选输出，不能仅因记录不存在就放行。冷计算及三级比较保留，
06～08原路径不变，无需重编主程序，08按原计划编译辅助等待库。
本地21项纯Python/AST/后台启动器替身检查通过，包含原空值复现、保留/回收两种记录、
错误证据拒绝、完整05编排到输出对照及防重复启动；未执行原生/GPU或本地编译。
归档及完整明文命令：
`test/distributed/results/20261130T101425Z_pd_s11_record_static_3edcdce9/server_command.txt`。
新服务器任务尚未启动，21项仅为本地修正检查，不计入第11步验收数量。
**原生日志分类失败（2026-11-30用户回传）**：
`test/distributed/results/20261130T101752Z_pd_s11_record_resume_f44be9e1`总退出码1，
执行1/4，S11-05报`原生日志出现超时请求的计算/分配或异常`；06～08未执行。
已发现代理新增的白名单遗漏：正式evidence查询会执行usage及cache，后者在协调器返回
GraphState；观测包装器将调用时active请求身份附到查询日志，旧规则只允许usage/end，
故正常cache查询也会触发该报错。此前本地替身未覆盖此正式取证调用，检查不完整。
已在独立修正副本补入只读cache，并在失败前保存具体异常事件；身份错误、查询错误、
计算/分配及迟到候选仍拒绝。24项本地Python/AST检查PASS，包含原误报复现、正常cache
查询接受和cache错误拒绝，归档`test/distributed/results/20261130T102802Z_pd_s11_cache_audit_static_1d1a747c`。
本轮尚未回传具体命中事件，不能据汇总确认只有cache而没有其他异常；下一步只读提取
该请求在P/D原生日志中的操作计数、旧规则拒绝事件、补入cache后剩余异常及cleanup。
不直接重跑、不重判原FAIL；新分类尚未服务器验收，01～04通过保持，本地未编译或执行GPU。
**cache误报确认与续验交付（2026-11-30用户回传）**：同目录只读诊断
`native_audit_20261130T103357Z_abdfdff1.log`显示P目标原生命令usage=228、cache=1、end=1，
唯一旧规则拒绝事件为第19行cache，完整身份一致、fields为空、error为空；加入cache后
P/D均无剩余异常，D没有该目标的原生命令记录。cleanup无强杀、残留或错误，确认本次
报错由测试白名单漏项导致；仍未完成输出对照，保持S11-05原FAIL，不将日志核对当作验收。
已准备`*_pd_s11_cache_resume_????????`后台命令，核对本次三份脚本回传摘要及原归档，
仅替换日志分类与失败事件留证，保留超时/压力/资源/输出链；05～08串行，失败即停，
01～04仅引用已通过报告。复用产物，无需更新Git或重编主程序，08辅助库按原计划编译。
分类检查24项通过后，新增3项纯Python命令接入/归档/防重复检查PASS，归档与完整明文命令：
`test/distributed/results/20261130T103631Z_pd_s11_cache_resume_static_445e555f/server_command.txt`。
后台启动使用替身，未在本地编译或执行原生/GPU，新服务器任务尚未启动。
**S11-05验收成功与S11-06失败回传（2026-11-30用户服务器执行）**：
`test/distributed/results/20261130T103902Z_pd_s11_cache_resume_c60d7af4`已结束，总退出码1，
执行2/4；S11-05 PASS、accepted_by=exact、18输出Token（含占用/恢复及冷计算对照），
按约定范围在主表标记验收成功，保留之前FAIL；结合01～04，第11步已通过5/8。
S11-06在`未证明优先淘汰较冷前缀并保留较新前缀`断言处FAIL，07～08未执行。
该断言合并要求淘汰计数增加、cache0匹配缩短至768以下及cache1仍匹配至少768，
总报告未包含哪一条件不满足。当前分页选页从triePages尾部优先选可回收叶子，未按
最近使用时间排序（src/fastllm.cpp第6010行起）；测试要求LRU可能与实现不符，
仍须核对本次cache_before/after证据及cleanup，不能据代码推断实际淘汰对象或直接放行。
下一步只读提取06三次请求/输出、缓存计数/前缀长度/页池及异常栈，不重跑01～05，
不直接启动07～08或修改生产代码。06冷计算对照尚未执行，原FAIL保留。
**S11-06定位完成（2026-11-30用户只读诊断回传）**：同运行目录保存
`eviction_diag_20261130T121839Z_2e8d49fd.log`。淘汰前cache0/cache1均可匹配768 Token，
淘汰后cache0仍768、cache1缩至384、新cache2为768；evictions由0增至144，
该计数跨所有层K/V池汇总，不能与单池16页直接比较。确认发生缓存淘汰，但对象顺序
不满足LRU；不是缺少淘汰证据。三请求各完成8 Token且无错误，活动引用为0，
cleanup无强杀/残留/错误，原任务PID已退出。冷计算对照被前置断言阻断，尚未执行。
源码选页从可回收列表尾部优先选择叶子，与本次新前缀先被缩短的观测一致；
LRU在既有通用KV管理需求及实现计划中已约定，不能删去顺序检查来放行。
下一步应修复正式公共分页缓存的LRU选择并保持引用/在途保护，在服务器更新、编译后
仅新目录复验06，再续验07～08；01～05保持通过。当前只完成定位与记录，未修改
生产代码、编译或启动任务。实际归档SHA256：run.py为
`6bf52cc7969dedb6c2e80220712110b38c71bd2df45faadab65968f0a75a1040`，observe.py为
`b14e32841f5d5469ef2324a241779efc48a6d6647e2df19ca6e1f3292f507e4a`，controller.py为
`bbb9f7d97b980cf759e4f2e1cef8ae19fd0c08845514bab357b520991ca03335`。
**LRU修复与复验准备（2026-11-30用户授权执行下一步）**：已修改公共C++页管理器，
新增独立使用序号，登记、取得引用和最后释放更新LRU，不改变内容版本；只读查询、目录
和分配预览不改变顺序。先用空闲页，再选最久未使用的无引用叶子；没有安全候选时明确
失败，删除原递归淘汰后代的分配回退，保留既有GPU同步/引用解除流程。
已有原生检查新增3项：旧前缀尾页优先回收、真实复用更新顺序且观测无副作用、共享引用
及受保护后代不可回收；与既有5项合计8项CPU页池检查，未执行原生或CUDA用例。
命令在新目录编译worker与页池检查器，先完成上述回归，再只运行06～08；原压力、LRU、
输出比较及在途条件保留，失败即停，实际worker进程路径与新产物摘要须一致。
3项本地Python AST/文件替身检查PASS，完整命令归档于
`test/distributed/results/20261130T123905Z_pd_s11_lru_push_static_f0a2b8bf/server_command.txt`。
已完成代码Review与差异检查；未本地编译或执行原生/GPU，也未启动服务器任务。
用户本轮要求推送sk；服务器按既有流程在远端合入master后更新本地master。命令在编译前
核对续验脚本结构，并分别保存编译与用例进度；构建源码摘要检查拒绝旧版本。
提交推送不代表服务器验收通过，S11-06仍待编译复验，07～08待续验。
**LRU构建后依赖核查失败（2026-11-30用户服务器回传）**：
`test/distributed/results/20261130T125010Z_pd_s11_lru_resume_5a2ee2a5`总退出码1，
Git为`57b7340d39cd604539622ddc7817fc2a5173062f`。driver第142行在编译成功返回、源码
摘要核对之后报`新产物动态库不符`。8项页池回归和S11-06～08均未开始，01～05继续通过。
该断言统一检查两个产物的not found、libcudart.so.12存在及CUDA13库不存在，失败消息未
区分产物和条件；仅凭汇总不能判断真实缺库、混用版本或对链接方式的检查误报。
下一步仅读取已保存的两个ldd stdout/stderr/退出码、链接命令、构建日志和CMake配置；
保留当前编译产物，确认原因后再决定修正检查或重新链接，不直接跳过依赖核查。
本轮仅审阅本地构建配置和更新记录，未本地编译或执行原生/GPU、未启动服务器任务。
**静态Runtime误报确认与产物复用命令（2026-11-30用户诊断回传）**：125010Z目录中的
`link_diag_20261130T130739Z_0dc2fcd3.log`显示configure/build_worker均exit0；worker的
libcudart/cuBLAS/cuBLASLt均来自CUDA12.6，检查器无libcudart动态依赖、链接命令含
`-lcudart_static`及CUDA12.6库路径，两个ldd均exit0、无not found及CUDA13库。
确认原编排对检查器强制动态Runtime属于误报；不会重编worker或改动生产代码来适配检查。
新后台命令保存原构建及二进制摘要，在独立目录复用build，分别验证worker动态Runtime
及检查器静态链接/已定义Runtime符号，再运行8项页池回归与S11-06～08，失败即停。
已通过01～05及原FAIL保留，原压力/LRU/三级输出比较不变，08辅助库仍按原用例编译。
9项本地Python/AST/文件替身检查PASS，覆盖静态/动态接受、缺库/错误版本/路径及证据
缺失拒绝、保留用例与移除重复编译；不计入S11验收，未本地编译或执行原生/GPU。
命令归档`test/distributed/results/20261130T131034Z_pd_s11_link_static_2e3f1803/server_command.txt`；
无需Git更新，新服务器任务尚未启动，S11仍5/8通过。
**符号门槛失败与移除（2026-11-30用户服务器回传）**：
`test/distributed/results/20261130T131838Z_pd_s11_lru_link_resume_774f22ed`exit_code=1，
复用125010Z构建，Git仍为`57b7340d39cd604539622ddc7817fc2a5173062f`。
driver第130行要求nm全局已定义符号中存在cudaMalloc而失败；仅说明该特定查询未匹配，
不能推出静态Runtime缺失、LRU修复失败或通过。页池及S11-06～08均未执行。
该门槛由代理新增，依据不足；此前替身按全局符号假设构造，未证明其必要性。
新命令移除nm查询及该断言，也删除symbol通过证据，静态检查仅标记链接证据范围；
保留ldd缺库、CUDA版本/路径、静态库链接及归档、源码和产物摘要检查，实际原生页池
回归仍必须8/8通过才能进入06～08，原压力/LRU/输出断言不变，01～05不重跑。
新目录`*_pd_s11_lru_ready_resume_????????`继续复用构建；6项本地Python/AST/文件
替身检查PASS，复现旧符号门槛并核对移除后原主流程不变；未编译或运行原生/GPU。
完整命令`test/distributed/results/20261130T132104Z_pd_s11_ready_static_1afb6fa7/server_command.txt`。
未启动服务器新任务，无需Git更新或重编worker，S11仍5/8通过；原FAIL全部保留。
**页池输出解析失败（2026-11-30用户服务器回传）**：
`test/distributed/results/20261130T132543Z_pd_s11_lru_ready_resume_7cfb0733`exit_code=1，
Git为`57b7340d39cd604539622ddc7817fc2a5173062f`。已越过依赖检查并执行页池程序，
driver第162行以`json.loads(native_text.strip().splitlines()[-1])`解析stdout末行报
JSONDecodeError。该假设由代理沿用，已有run_ft_paged_cache.py也同样处理，须依据实际
输出修正；目前缺少paged_check退出码及原始stdout/stderr，不能断定有尾部日志或原生失败。
S11-06～08未启动，原01～05继续通过。下一步仅读取上述三份已有文件，优先保留并复用
已执行证据，不直接重跑、不新增符号等未经实际证据支持的前置门槛；本地未编译或运行GPU。
**页池8/8通过与解析原因确认（2026-11-30用户服务器回传）**：同132543Z目录
paged_check.exit_code=0，stdout为CPU Instruction Info行及完整多行JSON，顶层PASS，
8项均PASS、各误差字段为0。末行仅为`}`，原编排将其单独交给json.loads导致父报告FAIL。
公共CPU页池回归在KV-01A独立标记验收成功，原父FAIL保留；第11步模型仍5/8通过。
本地页池运行入口改用既有parse_report，完整解析日志前缀后的JSON，不跳过破损外层。
7项Python/AST/输出替身检查PASS，覆盖多行解析、非零退出码/截断/数量不足/用例失败
拒绝，以及模型流程不变和已通过证据复用；未本地编译或运行原生/GPU。
新命令在`*_pd_s11_lru_cases_resume_????????`目录复制原页池输出和退出码，记录来源/
摘要并补齐结构化报告，不再执行页池程序，仅续验S11-06～08，原模型断言不变。
完整命令`test/distributed/results/20261130T133352Z_pd_s11_report_static_3d71cbc7/server_command.txt`；
服务器执行该命令无需Git更新或重编worker，08辅助库仍按原用例编译，命令交付时新任务尚未启动。
用户随后要求推送解析修复及记录到sk；尚未收到新模型续验结果。已交付命令校验旧源码
摘要，若服务器先更新本次Python修复，需核对差异并适配新续验清单，不修改历史清单。
**模型续验启动回传（2026-11-30）**：用户已启动
`test/distributed/results/20261130T133845Z_pd_s11_lru_cases_resume_61ed437a`，回传外层
stdout的controller运行中心跳，根exit_code/summary尚未生成。外层提示每30秒打印，
只表示当时仍在等待控制器；实际用例进度、耗时和Token计数位于controller.stdout.log及
progress.json，根汇总在控制器结束时生成。当前尚无上述进度内容，不能判断停在何处或
新增PASS；继续查看已有任务，不重跑、不改动服务。第11步仍按已确认范围5/8通过。
**模型续验最终结果（2026-11-30用户服务器回传）**：同133845Z目录已结束，根exit_code=1，
报告执行2/3；S11-06 PASS/exact，48输出Token含对照，按原压力/LRU/释放及输出范围在
主表标记验收成功，保留先前淘汰顺序FAIL；第11步01～06共6/8通过，不重跑通过项。
S11-07因`输出三级比较未接受；见逐请求comparison证据`FAIL，S11-08按失败即停未执行。
父driver的controller失败仅传播该失败；不是再次编译/链接/JSON解析失败。已走到输出
汇总检查，但未收到逐请求comparison原文，不能确定失败请求、首分歧、候选分数缺失
或实际候选不匹配，更不能归因为采样状态丢失或重算数值差异。
下一步只读提取07的comparison、首分歧两侧原生候选、failure.traceback及cleanup；
保持接受规则、压力条件和原始报告，不启动新任务或改动生产代码。本地未编译或运行GPU。
**S11-07逐请求证据回传（2026-11-30）**：同目录诊断
`s11_07_comparison_diag_20261130T140950Z_83ed9ff8.log`显示warm_history共64输出exact PASS；
target输入257/输出640，两侧采样配置一致（temperature=0.8/top_k=20/top_p=1/seed=20261130）。
首分歧为第182个输出，PD选择99965，full选择108471；两侧Top5名单与顺序均为
101187、100443、119419、110353、101311，两个实际Token均不在任一Top5内。
exact/top5为WARNING，near-tie因两侧own_logprob缺失为NOT_RUN；整体FAIL保留，
不能描述成三个等级均已计算且超出标准，也不能将Top5名单一致等同于实际Token互包含。
两侧均完成640输出，cleanup无强杀/残留/错误；本轮取证证明候选覆盖缺口，未证明输出
分歧由采样状态丢失、重算或纯浮点误差导致。源码核对普通TP两侧均mt19937_64，
不是旧Attention与普通TP随机引擎不同的情形。
当时计划补实际采样Token的原始分数及归一化证据，仅复验07；尚未修改代码或启动任务。
**vLLM采样候选对齐（2026-11-30用户授权）**：用户要求完全对齐vLLM后重跑本项。
C++协调器在正式采样后保存Top5与实际采样Token的原始分数及全词表归一化证据；Python
校验并去重为返回集合。严格双向互包含，near-tie用对方完整返回集合最低logprob减0.1，
不将集合重新裁剪成五项。0.1沿用项目约定，并非vLLM默认值；首次分歧后的历史不继续
比较，exact→top5→near-tie逐级接受与WARNING/SKIP保留，不执行numeric。
对照vLLM官方`tests/models/utils.py`文件blob `fd9889d1d88ffef5442e96e662f56f5d1ef78869`；
45项纯Python检查通过（含4项直接调用官方函数核对严格/near-tie接受与拒绝），另10项
命令AST/文件替身检查通过。原压力、采样、抢占重算与资源释放断言不变；未本地编译或
运行原生/GPU，不能据此将07标记验收成功。明文后台命令归档：
`test/distributed/results/20261130T145138Z_pd_s11_vllm_static_c404f15a/server_command.txt`。
命令自带修正，在新目录编译CPU候选协调器，复用已验LRU worker；核查原任务结束、
源码/产物摘要及锁，防重复阶段`*_pd_s11_vllm_sample_????????`。服务器工作区不需先
更新；原归档原样保留。仅调度07，不自动启动08，不重跑01～06；新任务尚未启动。
用户随后要求推送正式修正到sk；合入master并更新服务器后，需要适配新源码及产物清单
再复验，不能原样执行上述依赖旧源码摘要的临时副本命令或删除摘要校验。
**S11-07修正后服务器回传（2026-11-30）**：
`test/distributed/results/20261130T151305Z_pd_s11_vllm_sample_56078c59`根exit_code=1，
1/1用例FAIL：`输出三级比较未接受；见逐请求comparison证据`。新协调器源码摘要为
`f568fdf58ee9765a42a7c8e96eaf06ec39c4e94c02f278ad4c1bb3a6883de4e3`，二进制摘要为
`455473e7a57ac232ee6937394dd3709ce68bef17169d5866bb265372db1798ae`；沿用已验LRU worker。
Git57b7340d对应未修改的服务器工作区，本轮使用运行目录中的修正副本编译，并非因
未更新仓库而必然使用旧程序。controller/driver异常为单项FAIL的传播，非新增编译故障。
尚未收到本轮分级比较和cleanup；不将旧第182个分歧、缺分数/near-tie NOT_RUN直接当作
本轮原因，也不凭汇总认定分数超出0.1。下一步只读提取逐请求comparison、首分歧
Top5及实际Token分数、退出与释放证据；不重跑、不改规则或阈值。第11步仍6/8通过。
**用户调整执行范围（2026-12-01）**：明确要求“07不再测试，测试08”。停止本轮07
诊断/复验，保留该项FAIL与未验收；仅运行S11-08，不重跑01～06，也不将07计为通过。
08复用151305Z已编译协调器及LRU worker，在新运行目录编译CUDA等待辅助库，保持
GPU0 P/GPU2 D、TP1/Eager/pull；真实末层传输仍在途时制造P容量竞争，验证KV与
读者不提前释放、完成后安全解除占用、等待请求恢复，并与完整服务逐请求三级比较。
9项本地Python/AST/文件替身检查PASS，覆盖08唯一调度、原/已审更新源码兼容、原
断言与归档不变、未知改动/清理失败/重复/锁冲突拒绝及最终退出码；未编译或运行GPU。
命令仅读取原构建清单，另存执行源码检查与允许变化，未知源码变化仍拒绝；不要求07
准确性通过，但要求其任务结束且服务正常清理。防重复阶段`*_pd_s11_08_inflight_????????`，
完整明文命令：`test/distributed/results/20261201T004549Z_pd_s11_08_command_static_73ce60c2/server_command.txt`。
命令交付时尚未启动服务器08任务；随后收到以下结果。

**S11-08结果回传（2026-12-01用户服务器执行，非代理运行）**：
`test/distributed/results/20261201T005941Z_pd_s11_08_inflight_1e39fb24`汇总1/1 PASS，
execution_complete=true，S11-08按exact接受，130输出Token含实际生成及完整服务对照。
沿用GPU0 P/GPU2 D、TP1/Eager/pull：末层真实CUDA拷贝在途时制造P容量竞争，
在途KV/读者保护、传输完成释放、等待请求恢复及输出验证按约定范围通过。
主表S11-08标记验收成功；结合01～06为7/8通过，07保留原FAIL并按用户要求停止复验，
不得把跳过07或08局部通过扩大为第11步全部验收成功、其他配置或性能验收。
报告登记Git57b7340d，复用151305Z候选协调器，二进制摘要
`455473e7a57ac232ee6937394dd3709ce68bef17169d5866bb265372db1798ae`；LRU worker摘要
`a775950942df7bb74a9ba6fb2c3b3d8813e733b942c6c60efd38443247bec770`。
本次回传未包含根exit_code，记录以用户提供的完成报告为据，不补写退出码。
本轮仅更新验收记录，未编译、重跑08或启动下一阶段。

上述S11-08回传时第12步命令尚未交付；后续服务器执行证据见[第12步记录](#pd-step12-core-plan)。

建议先采用1P+1D、普通TP1、Eager、P→D pull；仅缓存淘汰项开启P Prefix，
其余按实际触发条件控制缓存，不展开Graph、TP/DP/EP和push交叉矩阵。

重点证明真实资源条件与正式状态迁移：副本已有请求导致的串行等待不能代替KV容量不足；
用较小的正式KV池及可释放竞争占用制造压力，不耗尽整张GPU显存。
单请求所需完整历史应能被池容纳；永久超过总容量的请求不能冒充可恢复压力场景。
S11-01保持默认增长预算512，剩余输出足够长以实际覆盖完整512预算；S11-03显式设128，
复用同等容量/输入条件及S11-01证据作对照，分别报告两个case，不把配置开关当通过证据。
S11-04仅测D容量队列取消，S11-05仅测P容量队列超时；P取消、D超时仍另行待验。
S11-06以P侧无引用Prefix缓存为代表，核对安全回收及LRU选择；D侧对应缓存矩阵暂缓。
S11-07必须有真实抢占、本地重算与继续生成证据；一次固定seed采样请求与无抢占对照
统一输入和参数，核对Token序号、输出长度及停止状态，不能以抢占计数增长单独判成功。
S11-08必须证明未完成的真实GPU访问与压力窗口重叠，逻辑pin、普通sleep不能替代在途证据。
命令采用16页×128 Token的正式KV池：D占用由1473输入+64输出的真实历史形成12页，
通过正式历史读者租约保留已到期的占用，观察等待/准入后释放；本项租约不冒充GPU在途证据。
S11-01/03统一257输入、640输出，分别验证默认512所需7页与显式128所需4页；
S11-07使用同样压力与显式128，固定seed采样，要求实际出现513 Token历史的容量等待，
释放竞争占用后在D本地重算512 Token并继续原请求。P侧用1792 Token待交接占用14页，
后续385 Token请求须因需要4页而等待；S11-02/08随后实际拉取并完成占用请求的生成以解除压力。
S11-06使用三份首Token不同的769 Token输入验证缓存淘汰，较冷前缀缩短且较新前缀保留；
S11-08仅对D HTTP父进程编译/启用一次CUDA队列等待辅助库，实际拷贝与完成查询保持原样，
超时自动放行必须FAIL；本轮不更改生产源码、Git或已运行服务。
当前已有容量等待及生成中的本地重算代码，但尚无上述真实压力验收；正式路径无法触发时
记录实现或观测缺口，不跳过关键断言、不替换成控制桩后声称通过。

所有成功生成请求按exact→top5→top5_near_tie逐级接受，不做numeric；证据缺失不能判通过。
各项记录实际页占用、等待/恢复轨迹、请求输出及清理；取消/超时项须验证预期终止和后续请求恢复。
有限请求批次结束后队列和活动占用归零；可回收缓存依策略保留，不能要求所有缓存页面均为零。
Router入口总积压上限/暂停阈值仍属另行设计范围，本轮不据8项推断任意负载下队列有界，
也不替代持续压测、性能或第12步真实故障注入。命令核对C06已验收产物和V66模型执行器，
持有公共PD锁、防重目录及已有任务检查，8项串行、每项独立部署与清理；清理异常停止后续。
报告保留MD/CSV/JSON/XLSX、PID、命令、stdout/stderr及退出码；原始生成与对照输入逐请求保存。
本地仅完成Review、Python语法/替身及文本检查，未编译辅助库、未加载原生、未执行GPU。
静态检查目录为`test/distributed/results/20261130T013144Z_pd_s11_command_static_c065baab`，
12/12 PASS、退出码0，不计入服务器8项验收。当前状态统一见主表。

</details>

<a id="pd-step12-core-plan"></a>
<a id="s12-01"></a>
<a id="s12-02"></a>
<a id="s12-03"></a>
<a id="s12-04"></a>
<a id="s12-05"></a>
<a id="s12-06"></a>
<a id="s12-07"></a>
<a id="s12-08"></a>

<details>
<summary>第12步核心用例范围与服务器验收证据</summary>

用户要求解释并筛选主要case，随后已要求可执行命令；主表S12-01～08共8项。
**服务器完成报告（2026-12-01，用户执行并回传，非代理运行）**：
`test/distributed/results/20261201T025201Z_pd_s12_router_resume_6105bb0a`报告8/8 PASS，
execution_complete=true；S12-01～08的成功生成与对照输出均按exact接受。
各项generated_tokens依次为16、16、48、48、48、256、16、16（含对照，不作为吞吐统计）。
运行配置为TP1/Eager，06和08为push，其余pull；01～06故障侧双副本，07/08隔离受影响
PD对后重建。覆盖真实worker/服务故障、同址重启、旧boot及旧尝试消息、在途传输中断，
范围及各项当前状态统一见主表；本次约定8项验收成功，不重复启动。
报告登记Git `57b7340d39cd604539622ddc7817fc2a5173062f`，CUDA12.6、SM70、V100，
本轮使用GPU0/1/2；设备列表包含GPU3不代表使用GPU3。warmup=0、iterations=1、repeats=1。
本次回传未包含根exit_code及独立cleanup文件，不补写其值；验收依据为用户提供的完整PASS报告。
此前三次启动FAIL与原目录/退出码保留。其余多rank/Graph/EP、完整双PD组持续服务、
其他传输端点/方向和长期故障压力仍属后续范围；本报告不代表性能或GPU重叠验收。
第11步07继续按用户要求停止复验；第13步尚未启动。本轮仅更新记录，未编译、重跑或推送。

以下保留启动失败与命令准备历史，不作为当前未验收状态：
**首次服务器回传（2026-12-01，用户执行）**：
`test/distributed/results/20261201T015318Z_pd_s12_core_a6d04c23`汇总FAIL，已报告1/8，
S12-01为`RuntimeError: 服务提前退出：p0; 清理失败`；失败在首个P服务启动就绪检查，
未进入worker故障注入，02～08未调度。父supervisor异常是停止调度的传播，不能作为原始根因。
随后用户提供`startup_diag_20261201T015723Z_1941f6aa.log`：P stderr明确为
`require 0 < tp-request-timeout <= tp-timeout and positive tp-queue-size`。命令显式设置
tp-timeout=60却遗漏request超时，后者默认120；是命令参数错误，参数校验即退出，未加载模型。
cleanup的error来自把退出码1按正常SIGTERM退出检查；forced/remaining/injections均为空，
三个记录PID均不存在，GPU进程查询为空；不能算真实故障隔离失败或资源泄漏。
仅在新目录脚本补`--tp-request-timeout 60`，其余故障/输出/释放及截止时间断言保持，
从01串行续跑8项，失败停止；不改正式校验、不更新Git、不编译、不覆盖原目录。
启动前通过正式CLI解析与validate_options验证P/D/full参数；旧失败范围、已结束/无残留、
脚本及产物摘要、共享锁与新阶段防重复检查保留。防重复阶段`*_pd_s12_timeout_fix_????????`。
12项本地纯Python检查PASS（含正式参数校验复现及修正验证），未运行原生/GPU；明文命令
归档`test/distributed/results/20261201T020117Z_pd_s12_timeout_command_static_2668a705/server_command.txt`。
**第二次服务器回传（2026-12-01，用户执行）**：
`test/distributed/results/20261201T020439Z_pd_s12_timeout_fix_9f4ffdee`汇总仍FAIL、1/8，
S12-01同样报`服务提前退出：p0; 清理失败`，02～08未执行。随后用户回传
`startup_detail_20261201T021736Z_1d5ebd62.log`：正式P/D/full参数核查通过，两项timeout均60，
首次参数冲突已解决；此次在Qwen3ProcessSession.wait_ready等待原生ready时超过60秒，
抛出`TimeoutError: session response deadline exceeded`。原生stdout/stderr为空，
只能确认启动等待超时，不能断言具体加载原因或GPU故障。cleanup.error来自服务退出1触发
正常SIGTERM退出检查，forced/remaining/injections为空；下次提交仍重新核对当前占用。
新目录测试包装只延长启动ready等待到600秒，继续调用正式完整ready校验；成功/异常均恢复
session运行timeout60，request60与Router120保持。原8项故障/输出/释放断言不变，
每30秒展示startup_wait状态与等待秒数。沿用原生产物，无Git更新/编译，历史FAIL不覆盖。
01～08串行续验、首项FAIL停止；防重复阶段`*_pd_s12_startup_resume_????????`。
11项本地Python检查PASS：正式会话ready成功/超时/非法协议、worker、KV及就绪后运行时限，
另核查原断言/报告范围保持、进度、防重复/占用锁与归档变更拒绝；未运行原生/GPU。
命令归档`test/distributed/results/20261201T022233Z_pd_s12_startup_command_static_7ceabd21/server_command.txt`，
该续验命令已由用户执行，结果见下方022913Z记录；本地检查通过不代表第12步验收成功。

**第三次服务器回传（2026-12-01，用户执行）**：
`test/distributed/results/20261201T022913Z_pd_s12_startup_resume_49cdae94`根exit_code=1，
S12-01 FAIL、报告1/8，原因为`RuntimeError: Router未就绪`。按归档执行顺序，
已越过p0/p1/d0服务加载/就绪检查，尚未进入故障注入；02～08仍未执行。
当前未回传本次cleanup和Router健康响应，提交续验前必须核查，不直接沿用前次无残留结论。
源码核查发现确定的测试命令错误：保存服务列表的JSON将(role,url)元组变成列表，读取后
直接传入Router，而正式C++探测按元组检查服务仍在登记列表中；成员不匹配时丢弃健康响应，
无法完成登记。PD-34对应构建源码亦如此；正式CLI使用元组列表，不存在此次测试入参问题。
修正只在新目录传入tuple(pair)，保留正式登记/健康检查、就绪等待120及原故障/输出/释放
断言；另外保存真实健康响应或连接异常，避免只有笼统未就绪摘要。复用已验产物，无Git更新/编译。
原FAIL保留，01～08串行、首项FAIL停止；防重复阶段`*_pd_s12_router_resume_????????`。
13项本地Python检查PASS：原JSON成员匹配失败复现、P/D双副本与完整对照的实际Router
构造适配边界、缺服务/不健康/连接异常仍拒绝，以及原断言/范围保持和防重/清理/归档守卫。
原生dispatch/IO/进程使用替身，未运行C++或GPU；该命令准备时服务器续验尚未启动。
明文命令归档`test/distributed/results/20261201T024529Z_pd_s12_router_command_static_e344a175/server_command.txt`。
随后用户执行并回传025201Z完整PASS报告，见本节开头。

2026-12-01命令准备记录（已由用户执行上述首次任务）：命令先查已有目录、锁、PID身份、
GPU占用及端口；复用S11-08已编译协调器、LRU worker、等待辅助库及PD-34核心，核对摘要，
不更新Git或编译。明文命令与29项本地Python/AST/进程替身检查报告保存于
`test/distributed/results/20261201T014221Z_pd_s12_command_static_75000c36`；未编译或运行GPU。
每30秒展示具体阶段及已输出Token数，首项FAIL即停止后续调度，报告保存MD/CSV/JSON/XLSX。
重点为故障请求有界结束、未受影响的独立副本继续生成、不完整KV不被当成有效输入，
以及故障组清理/重建后新请求恢复。预期注入的故障本身不是case失败；未满足故障处理断言才FAIL。
第8步取消/断连和第9步健康过滤、身份控制桩不能替代本轮真实worker/服务故障下的模型验收。

S12-01/02终止本轮隔离部署的真实原生worker，分别在Prefill及流式Decode期间触发；
首批采用普通TP1，不能宣称覆盖TP2/EP组内某一rank退出后的集合通信收尾。
S12-03/04针对服务进程带请求崩溃再启动，不以空闲注册/注销冒充；P/D各独立计1项。
S12-05隔离旧boot，S12-06隔离旧尝试transfer身份，两类不能相互替代。
迟到消息来自真实请求保存的控制消息，送入正式入口并核对新任务与输出；不重复PD-34的15项控制桩。
S12-06显式开启有限重试并在响应开始前触发，核对新配对、交接身份和总截止时间；
正式完成通知入口属于push，故06使用push；等待旧尝试注册后注入worker故障，保留真实
终态通知，再送入活动的新尝试所在D。成功输出/释放按transfer区分，不能误读旧尝试错误。
响应头已经发出后的故障不允许自动重试拼接，使用S12-02覆盖该边界。

S12-07/08必须先观测到真实GPU传输未完成，再注入一种明确的端点进程故障；
具体PID/进程归属及触发点须在准备命令时核查，不将单纯HTTP断连认定为CUDA传输已中断，
也不以直接伪造完成事件或Python异常替代真实传输异常。
部分拷贝发生后允许已有部分字节写入旧目标；要求该KV不标为完整、不进入Decode、不覆盖新请求，
不能把“失败后零写入”当作所有在途故障的通用条件。仅确认GPU访问结束后释放/复用；
无法确认时隔离受影响组，保留占用并通过受控清理/重建恢复，不强行清零引用。
首次通过仅覆盖实际选定的一种故障触发；其他源/目标端中断、CUDA错误类型和D→P故障另留后续。

优先采用已验证GPU0/1/2、普通TP1、Eager；故障端配置双服务（2P+1D或1P+2D），
S12-06/08固定push，其余P→D pull，Prefix与回传默认关闭。01～04在故障副本仍停机时
验证健康副本的真实请求及输出；不把这种共享对端的验证扩大为独立双PD组并行容错。
07/08隔离整对受影响服务，先确认HTTP/CUDA拷贝所有者退出，再结束模型worker并重建；
本轮不验该两项的独立健康PD组持续服务，该范围继续留待后续。
三卡部署不等于两个完全独立的PD组。完整双PD组隔离、多rank组内故障、Graph/EP矩阵、
机器掉电/驱动重置及长期反复故障压力留待后续，不自动扩成全矩阵。
准备命令时若故障会同时使共享端不可用或现有拓扑不能建立健康对照，应明确单项可验范围与缺口，
不得将随后重启才成功的请求当成另一组故障期间持续服务的证据。
成功生成及恢复请求沿用exact→top5→top5_near_tie；期望失败请求验证错误与输出终止边界。
每项单独保存故障前/中/后证据、身份、实际输出、占用保护及清理结果；只操作本轮拥有的进程。
上述准备阶段仅提供命令与本地检查，代理未启动、终止服务器服务或修改生产代码；后续用户执行结果见本节开头。第11步07仍停止复验，08通过结果保留。

</details>

<a id="s13-performance"></a>

<details>
<summary>第13步｜六项端到端性能命令与独立GPU时间线范围</summary>

**首次服务器回传与命令修正（2026-12-01，用户执行）**：060440Z目录
`test/distributed/results/20261201T060440Z_pd_s13_performance_aaababdf`报告1/6、首项FAIL，
原因为合并的输出完整性断言“输出异常、缺失或长度错误”；父回溯传播失败，其余5项未执行。
用户尚未回传原始响应，不能把该摘要解释成Top5失败，也不能断言具体HTTP错误或性能结果。
cleanup_error为空，未提供根退出码及独立cleanup，不推断无残留。
核查确定代理提供的命令误将每个服务CUDA可见设备限定为自身一张卡；正式IPC及配对要求
传输端可见源/目标并建立有向可达边。原第12步使用三卡轮转可见、计算卡排首位，模型仍是TP1。
先前本地替身检查未覆盖此部署与IPC约束组合；原16项检查PASS不代表该GPU配置正确。
修正命令先打印已有响应；仅匹配首次PD请求0 Token/未完成、内部HTTP400或明确不可达错误、
未生成reference取证/计时样本、实际单卡配置以及原任务退出/清理完成才启动；否则只提供诊断并停止。
新目录恢复GPU0/1/2轮转可见，仍P=GPU0、D=GPU2、full=GPU1、TP1；改善错误详情与报告标题，
其他完整语法树一致，包括6项、5轮、候选比较、计时、后端和释放断言，不改变正式源码或重编。
明文命令：`test/distributed/results/20261201T061857Z_pd_s13_visibility_static_6715576d/server_command.txt`。
同目录10项Python/AST/进程替身检查PASS（含源码排版兼容、计算卡不变、修改范围及拒绝守卫）；
无本地编译/原生/GPU运行，不是服务器验收。阶段目录`*_pd_s13_visibility_resume_????????`，
原FAIL保持，尚无通过项可复用，修正后从首项串行执行原6项；尚未收到续验结果。

以下为原命令准备范围与历史记录，当前状态见主表：

2026-12-01用户要求可执行命令。六项对应`prompt128/512/1024_output64_concurrency1/4`；
重复轮次不增加case数。P=GPU0、D=GPU2，完整服务=GPU1；TP1、pull、Eager、Prefix及回传关闭，
容量均2048 Token/page128，固定输入ID、贪心、seed20261130、EOS列表为空、64输出。
PD占2 GPU、完整服务占1 GPU，`full批耗时中位数 / PD批耗时中位数`仅是两种部署的延迟比；
不代表同GPU数量加速比或单位GPU收益。每端1批预热，5轮交替执行先后顺序，保留逐请求SSE与整批时间样本。
正确性取证批次使用相同并发，每对请求独立执行exact→top5→top5_near_tie；不执行numeric。
完成取证并确认释放后恢复原生会话的正式Python方法，停用候选包装与请求文件日志再计时；
计时输出逐请求匹配本端同输入、同配置下已获接受的完整Token序列，记录其来源，未匹配且无候选证据则失败。
不将取证耗时计入性能，不把其他请求的候选分数当作当前请求的新取证结果。
启动、候选取证、模型/资源核查、线程池初始化与文件输出位于计时外；HTTP/SSE收发、正式调度及等待属于共同计时范围。
输出Markdown/CSV/JSON/XLSX，JSON保留原精度；计时请求每个非空SSE块须含1 Token，避免将块间隔误称Token间隔。
PASS只表示六项测量及输出/路径/清理门槛通过，不承诺倍率大于1，也不代表GPU重叠通过。

复用S12已验候选协调器、LRU worker与PD-34核心，不修改生产源码、更新Git或编译。
明文服务器命令归档：`test/distributed/results/20261201T055820Z_pd_s13_command_static_52320862/server_command.txt`。
同目录16项本地Python检查PASS，覆盖正式CLI参数、SSE/逐请求拒绝、统计、候选开关与启动守卫；
使用进程/HTTP替身，未编译、加载模型或运行GPU，不是服务器性能结果。
服务器阶段目录`*_pd_s13_performance_????????`，父进程持有阶段及PD共享锁；已有目录不重复启动，
先核对S12结束与清理、PID、产物/源码、GPU空闲和端口。任一用例失败停止，保留历史和已完成报告。
GPU逐层时间线独立于本批六项，目前未提供采集命令、未启动，不能据此将第13步整体标为成功。

</details>

<a id="pd-16"></a>

<details>
<summary>PD-16｜多轮历史、本地 KV 优先复用｜部分验收</summary>

**验证更新（用户回传，2026-11-30）**：S10-01～S10-06核心范围PASS、输出exact；
包含三轮完整历史、真实D→P复用、本地优先、换P、修改历史和到期重算。证据见下方第10步记录。
此前2026-11-27尚待真实验证；当前验收和剩余范围统一见主表，其他配置与隔离不由本轮推断通过。

原始需求与历史记录：

- [ ] **PD 分离：历史随请求发送，KV 尽量复用。** 客户端或业务后端保存会话历史，每轮请求
  携带本轮需要的历史消息和新问题；P 根据完整的本轮输入处理，不依赖曾处理过前一轮。
  Router 保持默认 `cache_aware`，按前缀匹配和负载选择服务，允许各轮落到不同 P。
  同一会话使用稳定的会话 ID，各轮请求 ID 不同，交接及重试仍使用对应的唯一交接编号。
  P 优先复用本地有效 KV；开启回传后，Router 按会话关联上一轮 D 的来源信息，交给本轮 P 拉取，
  回传来源记录与路由绑定分别维护。缓存缺失或过期时，由 P 按本轮历史重算未能复用的部分，
  再处理新增输入，通过重算继续对话。
  会话绑定作为可选策略能力保留，不要求所有策略固定同一 P，也不统一套用两小时绑定超时；
  路由绑定、业务侧历史及 D 默认 480 秒的 KV 保留期限分别管理。
  记录日期：2026-11-25。实现：规则已确认，尚未实现。
  验证：无跨 P 多轮上下文、本地复用、回传开关、缓存缺失/过期重算及会话隔离的验收结果。
  下一步：细化会话字段与来源记录管理，接入历史输入、复用及重算路径，验证各轮请求的独立关联。
  功能定义见 [多轮历史与会话路由](../docs/pd_disaggregation/README.md#多轮历史与会话路由)。

</details>

<a id="pd-17"></a>

<details>
<summary>PD-17｜D→P 回传与 480 秒保留｜部分验收</summary>

**验证更新（用户回传，2026-11-30）**：真实多轮D→P、本地/远端复用、换P与默认480秒
到期重算已由S10-02～S10-06通过；S10-07/08调整测试等待时序后复验PASS、输出exact，
在途到期及取消释放按约定范围验收成功。首次观测失败历史保留，其他配置与压力故障范围不由本轮推断通过。
当前状态统一见主表。

**本次验证更新（用户确认）**：[PD-V02](#pd-v02) 的 480 秒保留、在途读者保护和关闭排空用例已通过；假时钟检查不能替代真实多轮 D→P 回传验收。

<a id="pd-step10-core-plan"></a>
<a id="s10-01"></a>
<a id="s10-02"></a>
<a id="s10-03"></a>
<a id="s10-04"></a>
<a id="s10-05"></a>
<a id="s10-06"></a>
<a id="s10-07"></a>
<a id="s10-08"></a>

**服务器中间结果（用户首次回传，2026-11-30，非代理运行）**：
运行目录`test/distributed/results/20261130T010410Z_pd_s10_core_220473e1`。
用户提供的总报告包含7/8条，`execution_complete=false`：S10-01～S10-06均PASS、接受等级exact；
请求数分别为6、6、4、4、4、4，生成Token数384、384、256、256、256、256，包含实际及冷对照。
六项合计28次请求、1792个输出Token；相应主表已标验收成功，后续只处理未通过/未确认项。
S10-07的原FAIL为`RuntimeError: 观测快照过期`，当时没有该项traceback、清理记录或总退出码。
S10-08尚未出现在首次贴出的报告中，当时不能认定未启动；后续诊断见下一段。
报告Git为`3cf08e88d989098f43d4f49fc4c63f8971050b93`，CUDA12.6、sm70、seed20261129。
当时提供只读采集命令，读取总/S10-07/S10-08退出码、traceback、cleanup、观测文件时序、CUDA等待标记及进程状态。
观测过期尚不能定位为生产KV回收错误，也不能当成无害告警放行；不放宽观测时效、不改写原报告。
测试观测层持锁读取状态，测试CUDA等待也可能影响后续提交；这只是静态排查方向，待服务器证据确认。
本轮未重新启动、停止或连接服务器任务，未编译或执行GPU。

**结束及失败定位（用户回传只读诊断，2026-11-30，非代理运行）**：
诊断目录`test/distributed/results/20261130T021544Z_pd_s10_read_diag_bcacb077`。
原总退出码1；S10-07和S10-08的子进程/worker退出码均1，均在等待真实在途观测时
因P观测快照超过5秒失败，未到到期或计划取消断言。前6项PASS保留。
两项cleanup均无forced/remaining/error，相关PID均已退出，诊断时目标端口及GPU任务为空。
S10-07等待标记02:10:05.605进入、02:10:10.436放行；S10-08为02:14:32.147进入、
02:14:36.999放行，均无闸门timeout；P最终观测在放行后恢复。stderr的取消/BrokenPipe
发生于失败收尾，不能据此宣称计划取消用例通过或生产KV生命周期故障已定位。

源码核查发现首批拷贝等待期间，正式传输线程仍需在管理锁内提交/回收后续CUDA资源；
这是可能阻塞观测的测试时序，尚无阻塞栈证明具体CUDA调用。只调整两项复验辅助逻辑：
在D→P的就绪通知边界延后最后一层，前序层通过原生事件完成并排空后，再发布末层并
插入原CUDA等待。所有拷贝、完成查询、取消、租约和回收仍由原正式路径处理；不改
生产代码，不改5秒快照/2秒query时效，也不把假完成、逻辑租约或普通sleep当成GPU在途。
新目录只执行S10-07/08，保存末层等待前排空证据及等待期间线程栈，原FAIL不覆盖。
已准备inline后台命令；本地仅静态/纯Python替身核查，未编译、未连接服务器或执行GPU。
本地检查目录`test/distributed/results/20261130T022439Z_pd_s10_tail_static_3f26bb12`，
退出码0；覆盖发布命令语法、原断言保留、末层就绪顺序、前序排空期间观测锁可用、
非目标路径直通、前序异常及多目标末层拒绝。仅为测试辅助命令核查，不计入服务器case验收。
当时两项尚待服务器复验，实际结果见下一段。

**复验完成（用户回传，2026-11-30，非代理运行）**：
目录`test/distributed/results/20261130T022856Z_pd_s10_tail_retest_6b56d371`，
总退出码0、报告PASS、`execution_complete=true`、2/2已完成、stderr为空。
S10-07为PASS、exact，4次请求/256输出Token；S10-08为PASS、exact，5次请求/256输出Token，
后者含1次预期在途取消请求，完成生成的请求按相同输入冷对照接受。
部署及断言沿用约定：普通TP1、Eager、P→D pull和D→P pull；仅改变测试就绪通知时序，
前序层按正式事件完成并排空后等待末层CUDA拷贝，原时效、到期/取消、资源及输出断言保留。
Git为`3cf08e88d989098f43d4f49fc4c63f8971050b93`，CUDA12.6、sm70、V100、seed20261129。
结合原目录S10-01～06的通过证据，第10步约定8项核心case全部验收成功；按所选通过记录
合计37次请求、2304输出Token（含实际/冷对照及1次预期取消），不把首次失败尝试并入该统计。
原FAIL及诊断保留；这次结果证明修正后的测试时序已通过，不能反推此前具体阻塞CUDA API已定位。
当时尚无第11步服务器报告；后续用户回传S11-01的503中间结果，见第11步记录。推进前须核查已有任务及S11-08同类等待辅助逻辑。
本轮仅根据用户报告更新记录，未编译、未连接或重跑服务器任务。当前状态统一见主表。

**第10步核心用例执行范围（2026-11-29，用户先要求筛选，随后要求全部8项命令）**：
主表S10-01～S10-08共8项；命令已由用户执行，2026-11-30回传原任务及两项复验结果见上文。
聚焦回传开关、真实多轮复用、本地优先、切换P、修改历史、默认TTL、在途到期及取消。
普通TP1、Eager，P→D先固定pull，D→P始终pull；通常1P+1D，切换P用2P+1D，
使用已验证GPU0/1/2拓扑。仅本地复用项开启P Prefix，其余按用例关闭以排除本地命中替代回传。

每个完成生成的请求均以相同Prompt Token IDs、输出长度、采样和EOS参数与冷计算对照
比较，沿用exact→top5→top5_near_tie逐级接受；前级未通过记录WARNING，后级未执行记SKIP，
不做numeric。后轮以本次实际历史形成输入，再把同一份输入交给对照，避免不同历史造成伪差异。
候选证据缺失不能将不一致输出记为通过。对照请求与各轮是对应case内部步骤，不冒充新增独立场景。
实际复用必须同时有来源身份、有效Token范围、请求级本地/远端复用量及完成的GPU拷贝证据，
并核查活动占用解除和正常清理；不能仅凭返回文本、会话ID或缓存计数判成功。

S10-06按命令真实等待默认480秒，用户已回传PASS；不以假时钟或缩短TTL替代默认时长验收。
S10-07/S10-08使用测试进程专属C++辅助库，在原cudaMemcpy2DAsync队列前放入
cudaLaunchHostFunc等待，扩大真实CUDA访问已提交但尚未完成的观察窗口；不改拷贝实参、
原生完成事件或正式调度/回收判断。回调只等本次放行文件，不调用CUDA，60秒超时自动放行
并令本项证据失败；不把逻辑租约或普通sleep当作在途证据，也不声称观测了拷贝引擎正在搬运的瞬间。
S10-07通过正式配置使用20秒TTL构造到期，不替代S10-06默认480秒的实际等待。
触发前后须同时见真实CUDA query未完成、D读取租约、P请求保护及两端原生导出分配仍存在；
释放后核对拷贝完成或取消排空，取消请求不得输出Token且后续请求可恢复。
辅助库仅在服务器本次结果目录编译并仅对指定P服务父进程的一次拷贝生效，不改项目源码。
Graph、异构TP/DP/EP、P→D push交叉矩阵及更多隔离/错误边界暂不纳入此核心建议；
容量压力归第11步，服务重启/传输故障归第12步，速度收益归第13步，不自动追加执行。
完整命令复用C06修复复验目录`20261129T154539Z_pd34_c06_retest_3fd9de53`的新PD核心与
V66模型二进制，核对原成功归档、源码/产物摘要、GPU/端口/进程；持有公共锁并检查阶段目录防重。
8项串行、每项独立部署和清理；功能失败保留报告后可继续下一独立项，清理异常停止后续启动。
每轮固定64个输出Token，通常1P+1D，切换P用2P+1D；实际请求完成并正常卸载后，在GPU0
加载完整TP1服务，以同输入冷计算作对照。报告分别统计实际请求、对照请求及预期取消请求。
Python观测层只记录真实状态、原样转发调用；所有核心推理、传输、租约及回收仍由正式C++路径执行。
每项及总报告保留MD/CSV/JSON/XLSX、PID、命令、stdout/stderr和退出码；所有临时文件位于本次结果目录。
当前HTTP没有候选证据；exact不同时保留WARNING和候选未执行/证据缺失失败，不声称三级都已完成。
本地完成代码Review及Python静态/替身检查；未编译辅助库、未加载原生或运行GPU，不作为上述8项通过证据。
当前状态统一见主表。

原始需求与历史记录：

- [ ] **PD 分离：KV 回传对齐 vLLM NIXL，D 解码完成后默认保留 480 秒。**
  采用下一轮 P 从上一轮 D 直接拉取历史 KV 的机制；Router/Proxy 按会话记录并转交来源信息。
  `bidirectional_kv_xfer` 默认 `false`，支持显式开启；本项 D→P 仅要求拉取，P→D 推送与拉取
  仍分别保留。关闭回传仍可进行多轮对话，由 P 计算本地未缓存的历史部分。
  P 先分配接收空间，不足时在 P 的调度等待队列等待；复用交接模块完成来源与有效前缀校验、
  按 P 布局重分片及完成判断，不将尚未计算 KV 的输出 Token 当作可复用数据。
  `decoder_kv_blocks_ttl` 默认 480 秒，可配置，从 D 完成本轮解码后开始计时，不因心跳续期，
  不限制当前解码时长。读取完成或到期后可解除保留；到期不再启动旧 KV 的读取，
  已在途传输必须实际结束后才能解除占用，再按其他引用与缓存策略回收。
  历史缓存缺失或过期时，P 根据本轮请求重算未能复用的历史部分；已提交传输仍遵循异常收尾
  与请求级重试规则，未完成接收的数据不能作为缓存命中。
  更新日期：2026-11-25。实现：回传路径、默认开关、保留期限及缓存缺失/过期重算规则已确认，尚未实现。
  验证：无多轮复用、空间不足等待、分片对齐、解码结束计时、配置覆盖、到期回收及重算的验收结果。
  下一步：补充配置、会话元数据及异常处理接入，验证长时间解码不受该 TTL 影响、
  期限内拉取、到期重算和在途传输的安全回收。功能定义见
  [KV 回传与多轮复用](../docs/pd_disaggregation/README.md#kv-回传与多轮复用)。

</details>

<a id="pd-18"></a>

<details>
<summary>PD-18｜P 只交 KV，D 生成首 Token</summary>

**验证证据（用户回传，2026-11-27）**：[PD-V06](#pd-v06)、[PD-V07](#pd-v07) 的仅首 Token、固定输出长度和固定种子采样等 case 与完整服务 exact 一致。范围为 pull/push TP1→TP1、Graph/Prefix 关闭、忽略 EOS；不覆盖 EOS 停止或异常恢复，当前状态及下一步见上方主表。

原始需求与历史记录：

- [ ] **PD 分离：P 只交接 KV，D 从首 Token 开始生成。** P 负责 Prompt Prefill 与 KV
  交接，不采样输出 Token；Router 向 D 提供原始 Prompt Token ID、生成规则和交接关联信息。
  D 从已生成 Token 数为 0 初始化采样与停止状态，所需 KV 全部可用后，重算 Prompt 末 Token
  获得 logits，生成首个及后续输出 Token。KV meta 保留真实有效范围，末 Token 重算不重复
  追加 Prompt；交接不携带 P 的首 Token、生成计数或随机数运行状态。
  D 被抢占后保留已有请求状态，在 D 本地重算缺失 KV 再继续生成；
  多轮回传只复用 KV，新轮生成状态重新初始化。
  更新日期：2026-11-25。实现：职责与首 Token 边界已调整，替代此前 P 产生首 Token 的方案，
  协议和正式执行路径尚未实现。验证：无 P 不采样、D 首 Token、位置与生成计数、停止条件、
  异常恢复及输出无重复/遗漏的验收结果。
  下一步：落实 KV-only Prefill 入口、D 生成初始化及末 Token 重算，补充协议与异常处理。
  功能定义见 [P→D 请求状态交接](../docs/pd_disaggregation/README.md#pd-请求状态交接)。

</details>

<a id="pd-19"></a>

<details>
<summary>PD-19｜JSON 元数据、身份及布局握手｜部分验收</summary>

**当前状态（2026-11-27）**：实现：已接入；验证：已通过（身份/元数据用例）；验收：部分验收。
**下一步**：核对正式三条交接路径与布局复用。

**本次验证更新（用户确认）**：[PD-V02](#pd-v02) 的 JSON 往返、身份和非法范围校验，以及 [PD-V04](#pd-v04) 的 GPU 拒绝后无写入用例已通过。

原始需求与历史记录：

- [ ] **PD 分离：采用统一 JSON meta 与握手布局复用的数据结构。**
  模型、TP 拓扑、KV 精度、分页或连续布局及层/头分布在握手时协商，以 `layout_id` 引用；
  每次交接只携带本次请求及 KV 位置等变化信息，meta 不包含 KV 数据本体。
  字段包括 `version`（首版为 `1`）、`kind`、`request_id`、`transfer_id`、`owner`、
  `layout_id`、`token_start`、`token_count`、`segments`、`retention`。
  重试使用新交接编号，实例标识区分不同启动；KV 位置采用已登记内存区域与块号或偏移，
  由后端解释。来源 meta 经 Router 转交拉取端；推送接收位置由 D 直接登记给 P。
  来源保留信息支持 D 解码完成后默认 480 秒的回传管理，沿用在途传输结束后回收的原则。
  标准 P→D 不传首 Token、生成计数或采样运行状态，不要求额外续跑 JSON；D 根据原始请求
  初始化生成。D→P 回传同样只复用 KV，不迁移旧轮生成状态；生成规则无需在 KV meta 中重复填写。
  记录日期：2026-11-25。实现：数据结构模式已确认，尚未实现。
  验证：无序列化、身份与布局校验、位置范围校验及三种交接路径的验收结果。
  下一步：细化字段类型、必填/可选规则、枚举及子结构，并接入交接 API。功能定义见
  [KV 交接 meta 数据结构](../docs/pd_disaggregation/README.md#kv-交接-meta-数据结构)。

</details>

<a id="pd-20"></a>

<details>
<summary>PD-20｜独立 KV 交接模块与统一 API｜部分验收</summary>

**当前状态（2026-11-27）**：实现：已接入；验证：已通过（protocol / IPC 用例）；验收：部分验收。
**下一步**：补两类执行后端的正式模型交接。

**本次验证更新（用户确认）**：[PD-V02](#pd-v02)、[PD-V04](#pd-v04) 已通过交接管理、逻辑映射和真实 GPU 后端的现有用例；正式模型的两类执行后端接入仍需验证。

原始需求与历史记录：

- [ ] **PD 分离：建立独立 KV 交接模块与统一 API。** 对外统一接口，内部按职责拆分文件，
  P、D 计算流程通过接口完成导出、接收与导入、完成与取消，复用现有并行计算流程。
  导出提供 KV 引用、布局与就绪依赖并保护传输数据；导入负责校验、目标空间准备、接收、
  按需重分片及 KV 可用通知；D 生成初始化由其请求调度与计算流程负责。
  完成与取消遵循交接状态机处理就绪通知、失败和占用解除。
  模块内适配 TP、Attention DP/EP 的布局差异，底层传输可替换；允许直接引用 KV 池数据，
  不强制额外复制，后续 D→P 回传复用同一机制。
  记录日期：2026-11-23。更新日期：2026-11-25。实现：原则已确认，尚未实现；已补充导出、
  准备接收、完成查询、取消四个接口的输入、返回及调用阶段草案，待审阅。
  草案区分拉取提交读取与推送登记接收位置，约定容量不足排队、两端就绪后提交推送、
  接收可用与源端解除传输占用分别判断，以及取消后等待在途传输结束再收尾。
  导出草案调整为 `export_kv(context, kv_view)`，标准交接不带续跑状态参数。
  验证：无该模块的验收结果。
  下一步：审阅接口草案，细化类型、正式调用位置、通知队列接入、逐层接入、文件拆分、
  布局适配与单机传输后端接入细节。草案见
  [交接接口与接入点草案](../docs/pd_disaggregation/README.md#交接接口与接入点草案)。

</details>

<a id="pd-21"></a>

<details>
<summary>PD-21｜异步传输任务与通知｜部分验收</summary>

**当前状态（2026-11-27）**：实现：已接入；验证：已通过（protocol / IPC 用例）；验收：部分验收。
**下一步**：补真实服务多 rank 汇总与异常收尾。

任务决策在 C++；当前仍通过 pybind11 复用 Python 线程、锁和队列原语，不是独立于 Python 的 C++ 服务。

**本次验证更新（用户确认）**：[PD-V02](#pd-v02)、[PD-V04](#pd-v04) 已通过现有完成、取消及在途保护用例；完整服务的多 rank 汇总和故障矩阵尚未验收。

原始需求与历史记录：

- [ ] **PD 分离：由独立 CPU 后台线程管理异步传输任务。**
  P、D 的 KV 交接模块通过后台线程跟踪本地传输状态、汇总相关 rank 的完成结果，
  推进失败处理与取消收尾；进度检查和收尾不依赖调度线程处理其他请求的进度。
  通过通知队列传递对应请求与交接的“就绪、失败、取消完成”；调度线程统一更新请求状态、
  可运行队列并安排计算，D 确认原始请求与生成状态初始化就绪后生成首 Token，
  继续遵守既有 TP/EP 组内同步顺序。
  仅在全部所需数据可用后报告接收就绪；取消继续遵循等待在途传输结束再解除占用的原则。
  记录日期：2026-11-25。实现：线程方案、通知队列及职责分工已确认，尚未实现。
  验证：无异步进度推进、多 rank 完成汇总、通知交付及取消收尾的验收结果。
  下一步：结合单机传输后端细化线程数量、检查频率、队列实现、唤醒方式和正式接入点。
  功能定义见 [异步传输任务管理](../docs/pd_disaggregation/README.md#异步传输任务管理)。

</details>

<a id="pd-22"></a>

<details>
<summary>PD-22｜CUDA IPC 与 GPU 异步拷贝｜部分验收</summary>

**当前状态（2026-11-27）**：实现：已接入；验证：已通过（IPC 24/24）；验收：部分验收。
**下一步**：补真实模型交接与 D→P 集成验收。

**本次验证更新（用户确认）**：[PD-V04](#pd-v04) 的当前 C++/CUDA IPC 24 项已全部通过；本条还包含真实模型交接与 D→P 集成要求，整项暂不标为验收成功。本次运行设备和拓扑未回传，不沿用旧版 V100 两卡配置作为本次环境。

原始需求与历史记录：

- [ ] **PD 分离：单机采用 CUDA IPC＋异步 GPU 间拷贝，跨机后续讨论。**
  P、D 部署在同一台服务器，覆盖 P→D 推送、P→D 拉取及按需开启的 D→P 拉取回传；
  继续遵循既定分片映射、完成判断和在途传输结束后回收的要求。
  通过 CUDA IPC 交换可共享显存句柄并建立跨进程映射；拉取由接收端发起拷贝，推送由源端
  按目标登记发起拷贝，后台线程跟踪实际完成状态并经通知队列报告。
  PD 使用独立传输连接及控制通道，与 TP/EP 通信隔离；建立访问关系前检查显存共享及
  P2P 条件，不满足时明确返回不支持。CPU 中转兜底列为下项后续功能。
  保留统一交接 API 与可替换后端边界；跨机传输不纳入首阶段实现与验收范围。
  记录日期：2026-11-25。实现：单机范围与传输方案已确认，尚未实现。
  验证：无跨进程推送、拉取、分片对齐、完成通知及不支持条件拒绝路径的验收结果。
  下一步：细化显存登记、IPC 映射生命周期、拷贝 stream、计算就绪依赖及完成事件的接入。
  功能定义见
  [传输后端实施范围](../docs/pd_disaggregation/README.md#传输后端实施范围)。

</details>

<a id="pd-23"></a>

<details>
<summary>PD-23｜CPU 内存中转兜底｜未验收</summary>

**当前状态（2026-11-27）**：实现：未实现；验证：待验证；验收：未验收。
**下一步**：后续讨论启用策略与缓冲方案。

仍为后续功能；目前不满足 GPU 直接传输条件时明确拒绝，没有 CPU 中转兜底。

原始需求与历史记录：

- [ ] **PD 分离：CPU 内存中转兜底列为后续功能点。**
  面向 GPU 间无法直接传输的场景，保留源 GPU → CPU 中转缓冲区 → 目标 GPU 的后续路径，
  复用统一交接 API、分片映射和异步任务管理；在实际传输结束后才允许复用相关缓冲区。
  是否启用中转兜底、适用条件、缓冲区预算、分块与同步方式后续讨论，不纳入首阶段实现与验收。
  记录日期：2026-11-25。实现：后续功能点已登记，具体策略待讨论，尚未实现。
  验证：无 CPU 中转正确性、容量管理、取消收尾及性能验收结果。
  下一步：明确启用策略及中转方案，再实现和验证。功能定义见
  [CPU 内存中转兜底（后续功能）](../docs/pd_disaggregation/README.md#cpu-内存中转兜底后续功能)。

</details>

<a id="pd-24"></a>

<details>
<summary>PD-24｜短 Prompt 推送与拉取时序｜部分验收</summary>

**当前状态（2026-11-27）**：实现：已接入；验证：已通过（IPC push / pull 用例）；验收：部分验收。
**下一步**：验服务级就绪顺序及容量等待。

**本次验证更新（用户确认）**：[PD-V04](#pd-v04) 已验证底层 push / pull 搬运；P 计算与 D 分配的服务级时序、容量等待仍需模型集成验收。

原始需求与历史记录：

- [ ] **PD 分离：短 Prompt 推送与拉取的基础交接时序对齐 vLLM NIXL。**
  拉取：Router 先交给 P；P 完成全部 Prefill 并返回来源信息后，Router 再将请求和来源
  信息交给 D；D 实际分配接收空间后主动读取。P 开算不等待 D 预留。
  推送：Router 将同一请求分别交给 P、D，P 计算与 D 分配可以并行；D 向 P 登记接收位置，
  P 完成 Prefill 且登记信息就绪后主动写入；支持 D 先准备好或 P 先算完两种顺序。
  D 根据 Prompt Token 数及本地模型、KV 精度、并行布局和已有缓存计算所需容量并实际分配；
  按 SGLang 方式保留 Decode 增长预算后判断容量；不足时统一在 D 的调度等待队列等待分配，
  已经算完的 P 保留源 KV，等待受取消、超时及背压规则约束。
  两种模式均由 P→D 直接传输 KV，入口只转交请求和元数据，
  复用统一 KV 交接模块、重分片与生命周期管理。
  更新日期：2026-11-25。实现：短 Prompt 时序对齐要求已确认，尚未实现。
  验证：无分发与分配顺序、推送两种就绪先后、容量不足等待及实际传输的验收结果。
  下一步：补充模式配置、交接接口及传输后端接入细节；长 Prompt 按下项已确认的逐层流程处理。
  功能定义与参考见
  [KV 推送与拉取](../docs/pd_disaggregation/README.md#kv-推送与拉取)。

</details>

<a id="pd-25"></a>

<details>
<summary>PD-25｜长 Prompt 逐层传输｜未验收</summary>

**当前状态（2026-11-27）**：实现：已接入；验证：待验证；验收：未验收。
**下一步**：验阈值、Graph 同步及真实重叠。

逐层通知代码已接入；尚无计算与传输实际重叠的 GPU 时间线和收益证据。

原始需求与历史记录：

- [ ] **PD 分离：按 Prompt 长度选择 KV 传输时机。** 短 Prompt 完成全部 Prefill 后再传
  KV，允许分块传输；长 Prompt 在各层 KV 就绪后逐层传输，与后续层的 Prefill 计算重叠。
  按单次请求的 Prompt Token 总数判断，参考 Splitwise 的 H100 实验结果，初始默认阈值为
  512 Token，支持配置调整：小于阈值算完再传，大于或等于阈值逐层传。FT 单机场景的收益
  仍需实测；该值不标为 vLLM 官方默认阈值，也不与 Chunked Prefill 的批次 Token 预算混用。
  长 Prompt 的拉取与推送均由 Router 提前分发请求给 P、D，P 开始 Prefill，D 分配空间。
  拉取：P 的来源位置准备好后，经 Router 把来源 meta 交给 D；P 通知某层就绪后，
  D 在目标空间和来源 meta 可用的前提下读取该层，P 继续计算后续层。
  推送：D 分配空间后直接向 P 登记目标 meta；P 在各层 KV 就绪且对应目标已登记后写入，
  与后续层计算重叠。两种模式的 KV 数据均在 P、D 间直接传输。
  来源 meta 与数据就绪分开；Prefill 完成时确认完整 KV 范围，P 不生成或补发首 Token。
  P 开算不强制等待 D 分配；D 无空间时在调度队列等待，P 保留已就绪 KV，空间就绪后补传，
  等待受既定取消、超时及背压规则约束。所需 KV、原始请求与生成状态初始化就绪后，
  D 调度 Prompt 末 Token 重算，生成首 Token 再继续后续 Decode。
  更新日期：2026-11-25。实现：目标、Splitwise 参考来源及初始默认阈值 512 Token 已确认，
  长 Prompt 逐层拉取与推送流程已确认，尚未实现。
  验证：无阈值边界、配置覆盖、逐层就绪与传输、容量等待、Decode 准入及性能验收结果。
  下一步：细化逐层事件、增量提交及完整范围确认接口，落实同步与 CUDA Graph 配合方案，
  实测校准阈值。功能定义见
  [按 Prompt 长度选择 KV 传输时机](../docs/pd_disaggregation/README.md#按-prompt-长度选择-kv-传输时机)。

</details>

<a id="pd-26"></a>

<details>
<summary>PD-26｜推送与拉取的完成判断｜部分验收</summary>

**当前状态（2026-11-27）**：实现：已接入；验证：已通过（缺层/完成用例）；验收：部分验收。
**下一步**：补多 rank 通知与首 Token 联动验收。

**本次验证更新（用户确认）**：[PD-V02](#pd-v02) 已验证缺层不能就绪，[PD-V04](#pd-v04) 已通过实际 GPU 完成检查；多 rank 汇总与 D 首 Token 联动继续验收。

原始需求与历史记录：

- [ ] **PD 分离：参考 vLLM 的推送与拉取完成判断。** 拉取由 D 确认所需读取任务全部
  实际成功完成；推送由 D 收齐预期 P 来源 rank 的实际写入完成通知，重复通知不重复计数。
  逐层、分块完成只计局部进度；须覆盖整个交接所需 KV，并汇总相关 D rank 的就绪状态，
  在必要重分片与同步完成、KV 可用且原始请求与生成状态初始化就绪后，由 D 安排首 Token
  及后续生成；失败、超时、取消按状态机处理，不等待 P 提供首 Token。
  更新日期：2026-11-25。实现：需求已确认，尚未实现。验证：无该完成判断机制的验收结果。
  下一步：补充完成通知、任务状态接口与按请求汇总方式。功能定义见
  [KV 交接完成判断](../docs/pd_disaggregation/README.md#kv-交接完成判断)。

</details>

<a id="pd-27"></a>

<details>
<summary>PD-27｜统一入口、输出顺序与断连｜部分验收</summary>

**验证证据（用户回传，2026-11-27）**：[PD-V03](#pd-v03) 覆盖 HTTP 部分响应、取消和已响应后禁止重试边界；[PD-V06](#pd-v06)、[PD-V07](#pd-v07) 覆盖 pull/push TP1→TP1 的真实模型流式/非流式及并发输出 Token exact；[PD-V08](#pd-v08)、[PD-V09](#pd-v09) 分别覆盖 push、pull 首输出后断连、请求释放且重试次数为 0。其他组合和重复消息仍独立验证，当前状态及下一步见上方主表。

原始需求与历史记录：

- [ ] **PD 分离：支持统一入口与结果输出。** 统一入口持有客户端连接，负责输出顺序、
  流式发送和断连处理；P、D 复用同一套内部事件上报机制，不直接向调用方发送。
  P 只上报 KV 准备、Prefill 完成或失败等状态；D 上报首个及后续全部输出 Token、生成结束或失败，
  由入口通过同一条连接按顺序输出。输出进度由入口维护，生成计数与采样状态由 D 维护，
  均不作为 P→D 交接字段；P 的状态通知不作为生成 Token 输出给调用方。
  更新日期：2026-11-25。实现：输出职责已调整，尚未实现。验证：无统一输出及断连处理的验收结果。
  下一步：补充内部事件协议与入口实现方案。

</details>

<a id="pd-28"></a>

<details>
<summary>PD-28｜交接状态机与 KV 占用管理｜部分验收</summary>

**验证证据（用户回传，2026-11-27）**：[PD-V02](#pd-v02)、[PD-V04](#pd-v04) 已通过现有取消、在途保护和释放检查；[PD-V08](#pd-v08)、[PD-V09](#pd-v09) 的 push、pull 实服务各 7 个拒绝、取消和断连用例通过。其他配置、真实服务超时、rank 故障及其余生命周期矩阵继续保留，当前状态及下一步见上方主表。

**换机后第 8 步执行范围（2026-11-29 用户授权）**：用户要求
“能在当前拓扑验证的就验证，不能验证的，后续验证”。GPU0/1/2 的 P2P
拓扑允许在其中部署 TP1→TP1、普通 TP1↔TP2、普通 TP1↔普通 DP2×TP1，或普通
TP1↔Attention DP2/EP2；须先验证新机模型服务与所用组内通信。现有生命周期入口为每配置
pull/push 各 7 项：错误 boot、过期控制请求、登记后/P 源就绪/D 接收准备/传输完成后取消、
首输出后断连，含重复取消与释放检查。多副本全部覆盖、Graph/Prefix 的实际路径仍需专项证据。
按 P/D 独占物理卡且全部 rank/副本参与的口径，三张互通卡不足以覆盖双端各两卡的完整部署；
GPU3 不具备与其余卡的直接 P2P，当前 PD 尚无 CPU 中转。优先推进尚未验收的
普通 TP1→TP2 与 TP2→TP1 生命周期：两个方向各 pull/push、每组 7 项，共 28 项，先用
Eager/Prefix/回传关闭。2026-11-29 用户已回传 TP1→TP2 的 V72/V73 各 7/7 PASS、
编排及运行核查 8/8 PASS；随后反向 TP2→TP1 的 V74/V75 也各 7/7 PASS、子组退出码 0、
编排与运行核查 8/8 PASS。两方向四种组合共 28 项生命周期的约定范围验收成功。随后用户回传
V76/V77 普通 TP1→DP2×TP1、load 的 pull/push 各 11/11 PASS、子组退出码 0、总编排
8/8 PASS；四个配对/断连场景均覆盖 D 副本 0/1，非目标副本不变、KV 全归还，传输方向
与清理核查通过。上述六组合共 50 项生命周期按各自范围验收成功；随后反向 V78/V79 的普通
DP2×TP1→TP1 也由用户回传各 11/11 PASS、子组退出码 0、总编排 8/8 PASS，双源
副本实际 Prefill、隔离、释放和进程清理通过。本机 V72～V79 八组合累计 72 项。
随后 V80/V81 Attention DP2/EP2→普通 TP1 已由用户回传各 11/11 PASS、子组退出码 0、
总报告 8/8 PASS；双源 Prefill、共享 EP 组身份、请求释放、传输方向和正常卸载检查通过。
本机十组合累计 94 项。现有 AllReduce 计数不覆盖直接 EP 集合通信，不把它当作通信量。
随后 V82/V83 同拓扑 D Graph 的 pull/push 各 11/11 生命周期 PASS、子组退出码 0、
两项 runtime PASS；共 22 项实际 Graph/请求释放通过，首次独立停机证据检查 FAIL。
原总报告与退出码 1 保留；最小入口修正后的 E09 已由用户回传 4/4 PASS，实际 Graph、
正常卸载与进程清理通过，V82/V83 按原用例与补验组合收尾。累计本机 V72～V83
十二组合 116 项生命周期通过，E09 四项独立另计；原 22 项未重跑。随后 V84/V85
普通 TP1→TP1 D Graph 的 pull/push 各 7/7 PASS、子组退出码 0，总编排 8/8 PASS；
实际 Graph、分页 KV/请求释放及正常卸载核查通过。随后 V86/V87 普通 TP1→TP2
D Graph 的 pull/push 各 7/7 PASS、子组退出码 0，总编排 8/8 PASS；双 rank Graph/NCCL、
分片、传输方向与正常卸载检查通过，9 个进程无强杀或残留。随后 V88/V89 反向
TP2→TP1 D Graph 的 pull/push 也各 7/7 PASS、子组退出码 0、总编排 8/8 PASS；
P 双 rank NCCL、源分片、D Graph、释放及正常卸载检查通过，9 个进程无强杀或残留。
随后 V90/V91 普通 TP1→DP2×TP1、load、D Graph 的 pull/push 各 11/11 PASS、
子组退出码 0、总编排 8/8 PASS；四个场景覆盖双目标副本，隔离、实际 Graph、释放、
传输方向及正常卸载检查通过，10 个进程无强杀或残留。随后 V92/V93 普通 DP2×TP1
→TP1、load、D Graph 的 pull/push 各 11/11 PASS、子组退出码 0、总编排 8/8 PASS；
四个场景覆盖双源副本，实际 Prefill、隔离、D Graph、释放、传输方向及正常卸载检查
通过，10 个进程无强杀或残留。随后 V94/V95 普通 TP1→Attention DP2/EP2、load、
D Graph 的 pull/push 各 11/11 PASS、子组退出码 0、总编排 8/8 PASS；双目标覆盖、
分页到连续 KV、共享 EP 组 Graph 复用及请求/传输占用释放通过；正常卸载原文确认
D 两 rank 固定 KV/Graph 清零，9 个进程无强杀或残留。本机 V72～V95 二十四组合
累计 224 项生命周期通过。用户随后明确回传 V98/V99 双端 Eager、仅 P Prefix 开启
的总报告 PASS 及 PD 验证 PASS，按每方向 9 项共 18 项与共同收尾范围验收成功；
该次无目录/逐项表/退出码/原始运行日志，不编造实测值。用户随后单独确认 V96/V97
P Prefix、D Graph 生命周期 PASS，按两方向各 9 项与共同收尾范围验收成功，
已知原目录但未回传逐项表及原始运行日志。V72～V99 累计 260 项，E09 四项独立
另计；V96～V99 共 36 项完成。用户随后单独确认 V100 TP1→TP2、P Prefix/D Graph
pull 生命周期 PASS，按既定 9 项与运行/正常卸载范围验收成功；未回传目录、逐项表、
退出码及原始运行日志。用户随后明确确认 V101 同配置 push 生命周期 PASS，按既定
9 项及运行/正常卸载范围验收成功；该次也仅有 PASS 标题，未回传原始证据。
V100/V101 两方向共 18 项完成。用户随后明确确认 V102 同拓扑 P Prefix/D Eager
pull 生命周期 PASS，按既定 9 项与运行/正常卸载范围验收成功；该次仅有 PASS 标题，
未回传原始证据。用户随后明确确认 V103 同配置 push 生命周期 PASS，按既定
9 项及运行/正常卸载范围验收成功；该次也仅有 PASS 标题，未回传原始证据。
V102/V103 两方向共 18 项完成。用户随后明确确认 V104 反向 TP2→TP1、P Prefix/D Graph
pull 生命周期 PASS，按既定 9 项与运行/正常卸载范围验收成功；该次仅有 PASS 标题，
未回传原始证据。用户随后明确确认 V105 同配置 push 生命周期 PASS，按既定
9 项及运行/正常卸载范围验收成功；该次也仅有 PASS 标题，未回传原始证据。
V104/V105 两方向共 18 项完成，本机 V72～V105 累计 314 项；完成项不重跑。
随后用户回传 V106 启动检查 FAIL（端口绑定 Address already in use）、process_cleanup PASS，
编排仅 2/5 项，9 项生命周期未执行；失败目录及证据保留，代理未提交新任务。
随后只读诊断补齐原退出码 1，确认当前四测试端口/TCP/GPU 查询为空，旧测试及监护 PID 已不存在或不可读。
历史占用原因仍未证实；随后提供独立目录原 runner 续验，后台等待端口后执行完整启动检查。
用户随后明确回传 V106 同配置 pull 续验总报告 PASS，按既定 9 项及运行/清理范围验收成功；
本次仅有 PASS 标题，续验目录、退出码及原始日志未贴出。原失败及退出码 1 保留，
本机 V72～V106 累计 323 项，完成不重跑；随后 V107 旧命令因引用原失败目录而启动前退出，
随后提供选择续验目录的更正命令，用户明确回传 V107 同配置 push 生命周期 PASS，
按既定 9 项及运行/清理范围验收成功；本次仅有 PASS 标题，未回传目录、逐项表、
退出码或原始运行日志。V106/V107 两方向共 18 项完成，本机 V72～V107 累计 332 项。
随后 V108 TP1→DP2×TP1、P Prefix/D Graph pull 首次启动检查端口冲突、退出码 1；
修正编排后用户明确确认续验总报告 PASS，按既定 15 项及运行/清理范围验收成功。
本次仅有 PASS 标题，未回传续验目录、逐项表、退出码或原始运行日志；原失败保留。
本机 V72～V108 累计 347 项，完成不重跑。用户随后明确回传 V109 同配置 push 总报告
PASS，按既定 15 项及运行/清理范围验收成功；本次仅有 PASS 标题，未回传目录、
逐项表、退出码或原始运行日志。V108/V109 两方向共 30 项完成，本机 V72～V109
累计 362 项，本批完成，不重跑已通过项；第 8 步其他范围仍待展开。
既有 V08/V09、V64/V65 验收保留，不因换机自动重跑全部已通过项。
传输进行中精确取消、真实超时和其他资源故障需补专门触发及断言；杀 rank/重启等归第 12 步，
不把现有“传输完成后取消”当作覆盖全部故障。已列明的普通 DP2×TP1 与 Attention
DP2/EP2 可行方向及本批 Graph 扩展已通过，后续逐项展开 Prefix；在途取消、超时、
并发取消等缺少脚本的场景属于待补测试，不能归为拓扑不可验而直接跳过。双端各两卡的
完整配置、涉及 GPU3 跨卡 P2P 的正常交接等硬件受限组合留待后续，不记 PASS，也不要求
本轮实现 CPU 中转。各组独立记录范围与状态，已通过项保留；不恢复第 7 步。

**第 8 步剩余量盘点（2026-11-29，V109 已确认通过后）**：本机 V72～V109
三十八组合明确确认通过的生命周期为 362 项，即 V72～V99 的 260 项、V100～V107 的
72 项及 V108/V109 的 30 项；E09 独立补验 4 项另计。V106/V108 原端口启动失败及
退出码 1、V107/V109 原来源核查退出均保留为历史。
本批已交付用例全部完成，剩余 0 项；这不代表第 8 步全量验收通过。后续仍有其他
Prefix 配置、并发/在途取消、真实超时等可测范围待展开，以及硬件受限组合留待后续。
新批次须先明确独立验收范围并确认服务器已有任务，不重跑已通过项。
这只是已确定批次的计数，未固定第 8 步所有扩展矩阵的总数，不能据此给出全量
剩余数或完成百分比。
此前列明的 Graph 扩展批次为 P Eager、D Graph 开启、双端 Prefix/回传关闭，
pull/push 分别执行：普通 TP1→TP1、TP1→TP2、TP2→TP1 各 2×7=14 项；
普通 TP1→DP2×TP1、DP2×TP1→TP1、TP1→Attention DP2/EP2 各 2×11=22 项，
双副本展开方式沿用当前四个配对/断连场景各覆盖两个副本的口径。
共 6 种部署、12 个传输模式组合、108 项生命周期；已通过的 Attention DP2/EP2→TP1
D Graph（V82/V83）不再计入，也不因换机重复旧 Eager 验收。108 是上述明确范围的
此前确定的 Graph 扩展批次数量，不是第 8 步全部剩余量。其中普通 TP1→TP1 的
14 项（PD-V84/V85）、TP1→TP2 的 14 项（PD-V86/V87）、TP2→TP1 的 14 项
（PD-V88/V89）、TP1→普通 DP2×TP1 的 22 项（PD-V90/V91）、普通 DP2×TP1→TP1
的 22 项（PD-V92/V93）、普通 TP1→Attention DP2/EP2 的 22 项（PD-V94/V95）
均已由用户回传验收成功。本批次 108/108 项全部完成，剩余 0 项；已完成项不重跑，
不能把这项批次结论扩大为第 8 步整体完成。
仅 P Prefix 开启的 TP1→TP1：D Graph 配置 V96/V97 与双端 Eager 配置 V98/V99
均已由用户分别明确确认通过，各含 pull/push 两方向各 9 项，四组合共 36 项完成。
V96/V97 已知运行目录，两组均未回传逐项表及原始运行日志；按用户确认的既定范围
登记验收成功，不编造未读实测数据，已完成项不重跑。
其他 Prefix 配置、并发取消、传输在途取消及真实超时仍需展开独立 case 清单，
不能把尚未定义的场景数编造成准确总数，也不能因现有
脚本尚缺覆盖而当作拓扑不可测。回传/多轮复用归第 10 步，rank/服务故障隔离归第 12 步，
不混入本次第 8 步计数；双端各两卡的完整部署及 GPU3 跨卡 P2P 正常路径继续留待后续。

原始需求与历史记录：

- [ ] **PD 分离：支持交接状态机与 KV 占用管理。** 覆盖准入、P 计算与 KV 传输
  （短 Prompt 算完再传；长 Prompt 按层就绪传输，与后续层计算重叠；D 接收）、D 就绪接管、
  D 重算 Prompt 末 Token 并生成首 Token、D 后续生成和完成，
  以及取消、超时、失败与重复消息处理。
  **等待在途传输结束再回收。** 推送与拉取均保护仍被传输访问的源 KV、发送缓冲区及
  D 端接收空间，实际读写结束后才解除传输占用；请求取消、超时或失败时停止提交后续任务，
  已在途任务仍须等待结束，不能仅因请求结束、取消或超时而强制回收。其他请求可使用
  独立的空闲空间继续处理。
  支持直接从 KV 池读取传送，读取期间保护源 KV；完成后解除对应占用，按引用与缓存策略
  保留或归还空闲块，不释放整个 KV 池。若使用独立发送缓冲区，源 KV 保护到复制完成，
  发送缓冲区保留到发送完成；不统一要求等 D 接管才解除源 KV 占用。
  复用现有引用与回收机制，每次占用只解除一次，避免遗漏清理或提前复用仍有异步读写的缓冲区。
  更新日期：2026-11-25。实现：状态流转与占用规则已记录，尚未实现。
  验证：无正常交接及异常清理的验收结果。
  下一步：补充具体通知、超时、重试和异常状态转换方案。

</details>

<details>
<summary>PD 初始设计状态（2026-11-21，后续进度见上表）</summary>

记录日期：2026-11-21。状态：待补充具体方案、待实现。不支持 PP。
功能范围见 [PD 分离实现清单](../docs/pd_disaggregation/README.md)。本次仅记录需求。

</details>

## 通用 KV 容量管理

<a id="kv-01"></a>

<details>
<summary>KV-01｜PD / 非 PD 共用淘汰、抢占与重算</summary>

当前状态见主表；公共CPU页池回归的独立范围和证据见KV-01A。
**历史状态（2026-11-27）**：实现：部分实现（PD 已接入）；验证：待验证；验收：未验收。
当时下一步：核对公共接口，补跨路径压力验收。

PD 中已有容量、淘汰与恢复代码；不能据此认定与非 PD 已完成共用和全部语义对齐。

原始需求与历史记录：

- [ ] **KV 淘汰、抢占与重算恢复对齐 vLLM V1，PD 与非 PD 共用。** 需要空间时，优先使用
  空闲空间，并按 LRU 淘汰无有效占用的可复用缓存；P、D 启用缓存时均适用。
  运行请求、在途计算或传输仍引用的 KV，以及回传保留约定仍保护的 KV，不能按普通冷缓存淘汰。
  淘汰后仍不足，新请求继续在所属实例排队；运行请求下一步无法分配 KV 时，由实例调度器
  选择可安全抢占的请求，释放该请求占用并重新排队，共享 KV 保留其他有效引用。
  保留原始 Prompt、已生成 Token、生成计数及采样、停止状态；恢复时复用有效前缀，
  重算缺失 KV 后继续生成，不要求整份 KV 备份到 CPU。
  PD 的 D 在本地执行恢复重算，不要求交回 P 或触发 Router 请求级重试；
  统一入口保留输出进度，重建历史 KV 不重新采样或重复发送已有输出 Token。
  复用 FT 的现有缓存、调度与计算流程，PD 补充接收、待交接、传输和回传保留状态的占用检查，
  资源复用仍须等待此前计算及在途传输结束。512 Token 准入预算按已确认要求独立保留。
  记录日期：2026-11-25。实现：行为对齐要求已确认，尚未实现。
  验证：无 LRU 淘汰、受保护缓存排除、新请求等待、运行请求抢占、本地重算后输出连续、
  共享 KV 与在途保护的跨 PD/非 PD 验收结果。
  下一步：补充引用判定、抢占选择及队列顺序、重算入口与状态保持方案。功能定义和参考见
  [通用 KV 淘汰、抢占与重算恢复](../docs/pd_disaggregation/README.md#通用-kv-淘汰抢占与重算恢复)。

</details>

<a id="kv-01a"></a>

<details>
<summary>KV-01A｜公共分页管理器CPU回归（含LRU）</summary>

验收来源：2026-11-30用户回传服务器
`test/distributed/results/20261130T132543Z_pd_s11_lru_ready_resume_7cfb0733`中的
`paged_check.exit_code=0`及完整stdout，8/8 PASS；非代理执行。编译产物来自125010Z构建，
Git为`57b7340d39cd604539622ddc7817fc2a5173062f`，CUDA12.6/sm70；本项实际后端为CPU。
用例为paged_complete_pages_and_values、paged_position_isolation、
paged_multi_manager_common_prefix、paged_clear_active_and_recycle、paged_pool_eviction、
paged_lru_oldest_suffix、paged_lru_reuse_and_observation、paged_lru_protected_descendant；
均报告最大/平均绝对误差及超阈值元素数为0。正式页管理器由C++实现，Python仅编排/报告。
原父报告因错误解析多行JSON而FAIL，原样保留；续验另建报告并引用原页池证据，不重跑。
通过范围仅为上述CPU页池行为，不代表CUDA算子、模型生成、S11-06～08或性能验收。

</details>

## KV 存储布局与管理统一

<a id="kv-02"></a>

<details>
<summary>KV-02｜普通 TP / Attention DP/EP KV 布局统一｜未验收</summary>

**当前状态（2026-11-27）**：实现：未实现；验证：待验证；验收：未验收。
**下一步**：讨论布局、管理接口与迁移范围。

原始需求与历史记录：

- [ ] **统一普通 Qwen3 TP 与 Attention DP/EP 的 KV 存储布局和管理方式。**
  实现：仅记录统一目标，尚未实施；当前普通 Qwen3 TP 使用分页 KV，Attention DP/EP
  使用连续 KV。验证：无统一后的跨场景结果；两条现有路径的局部 PASS 不能替代此项。
  下一步：讨论目标布局、管理接口、迁移范围及验证矩阵。

记录日期：2026-11-21。状态：待讨论、待实现。
当前普通 Qwen3 TP 使用分页 KV，Attention DP/EP 使用连续 KV；后续将两者统一，
目标布局与具体方案后续讨论。本次仅记录需求。

</details>

## KV 分层缓存

见 [FT KV Cache 分层存储设计](../docs/kv_hierarchical_cache.md)，包含启动示例、主机内存预算、写入时机和前缀回载流程。

<a id="kv-03"></a>

**KV-03｜命令行总开关**

2026-12-15 用户确认 FT 采用 SGLang 的总开关模式，命令行参数与 SGLang 同名。

- 主参数为 `--enable-hierarchical-cache`，兼容 SGLang 的别名 `--enable-hicache`。两者是同一个布尔开关，无需附加参数值。
- 默认关闭，省略开关时保留现有 KV 缓存行为。后续引入的 `--hicache-*` 参数沿用 SGLang 对应名称，单独指定这些参数不会开启分层缓存。
- 命令行验收覆盖省略开关、使用主参数、使用别名三种情况，检查正式服务入口解析并传递的开关值依次为关闭、开启、开启。

命名依据见 [SGLang 服务参数说明](https://docs.sglang.io/docs/advanced_features/server_arguments#hierarchical-cache)及 [memory.py:109–112](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/arg_groups/fields/memory.py#L109-L112)。

<a id="kv-04"></a>

**KV-04｜自动分配的主机内存占比上限**

2026-12-15 用户要求 FT 沿用 SGLang 的 `--hicache-host-memory-fraction` 参数。

- 接受浮点数，默认 `0.8`，取值范围为 `(0, 1]`。仅在开启 [KV 分层缓存](#kv-03) 且自动分配容量时生效。
- 同一实例在本机的所有 Rank 共用一份 CPU KV 缓存预算。预算上限为扣除系统预留后可用的主机内存乘以该比例，实际分配可以更少。
- 例如扣除预留后还有 100 GiB 可用内存，比例为 `0.8`，则本机 4 个 Rank 合计上限为 80 GiB，均分时每个 Rank 的预算为 20 GiB。
- 验收时核对省略参数、显式传入 `0.5` 和 `1` 的配置结果，检查拒绝零、负数和大于 1 的值，并核对同机多 Rank 的合计预算。

参数定义及自动分配条件见 SGLang [memory.py:133–136](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/arg_groups/fields/memory.py#L133-L136) 和 [hicache_hook.py:167–176](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/arg_groups/hicache_hook.py#L167-L176)。

<a id="kv-05"></a>

**KV-05｜写入策略选择**

2026-12-15 讨论引入 SGLang 的 `--hicache-write-policy`。建议默认直写 `write_through`，另支持选择性直写 `write_through_selective` 和淘汰时写回 `write_back`。三种策略的触发条件与示例见[写入策略说明](../docs/kv_hierarchical_cache.md#write-policy)。

本项验收命令行策略选择。核对省略参数时的默认值、三个合法值的解析与传递、非法值的拒绝行为，以及单独指定策略时总开关保持关闭。实际 KV 传输与前缀复用需独立验证。

<a id="kv-06"></a>

**KV-06｜PD 分离场景下的 KV 分层缓存**

2026-12-15 用户要求先记录议题，后续单独讨论。届时再确定 P 端和 D 端能否独立启用分层缓存，以及 CPU 缓存命中时如何与 P → D 的 KV 交接配合。

<a id="kv-07"></a>

**KV-07｜KV 分层缓存传输后端选择**

2026-12-15 用户确认沿用 SGLang 的 `--hicache-io-backend` 参数名，FT 默认 `auto`，可用 `direct` 强制 DMA 拷贝或 `kernel` 强制 GPU 搬运算子。该参数同时控制卸载和回载，选择规则见[传输后端设计](../docs/kv_hierarchical_cache.md#io-backend)。

本项验收命令行解析与配置传递。核对省略参数时使用 `auto`、三个合法值原样传递、非法值被拒绝，以及单独指定后端时总开关保持关闭。实际 GPU 搬运路径和性能需独立验证。

<a id="kv-08"></a>

**KV-08｜主机内存缓存模式**

2026-12-15 用户确认第一阶段仅支持 `cache`，CPU 内存作为 L2 保留可复用的 KV 副本，无需配置 L3。

本项验收模式配置。开启分层缓存时，省略参数和显式指定 `--hicache-host-memory-mode cache` 均应选择 `cache`。单独指定模式不得开启分层缓存。第一阶段应拒绝 `buffer_only` 并提示需要 L3 支持，其他非法值也应报错。

<a id="kv-09"></a>

**KV-09｜主机内存中转模式**

2026-12-15 用户确认接入 L3 后再支持 `--hicache-host-memory-mode buffer_only`。L3 后端另行选型。

验收时验证未配置 L3 时拒绝中转模式。配置 L3 后，待 KV 写入完成，复用 CPU 中转缓冲区并淘汰 GPU 副本，再用相同前缀请求验证 KV 能从 L3 正确回载，且没有命中本机 L2 副本。

## 实例内部请求路由统一

<a id="rt-01"></a>

<details>
<summary>RT-01｜实例内路由统一与默认 load｜未验收</summary>

**当前状态（2026-11-27）**：实现：部分实现（PD/配置已接入）；验证：待验证；验收：未验收。
**下一步**：核对完整服务共用与默认/显式策略。

后续 PD 接入已添加 Attention DP/EP 的 load 路径，配置允许并默认选择 load。完整推理服务与 PD 是否全面共用仍需核对；下面“load 尚未实现”为较早记录。

原始需求与历史记录：

- [ ] **统一普通 DP 与 Attention DP/EP 的请求分配接口和路由策略。**
  更新日期：2026-11-24。状态：待实现。
  仅规定单个 FT 推理服务内部的 DP 副本选择；完整推理服务以及 P、D 服务内部共同适用。
  跨服务 Router 的八种策略见 [Router 策略支持](../docs/pd_disaggregation/README.md#router-策略支持)，不由本条决定。
  统一实例内部请求分配入口，复用轮询、前缀匹配和 `load` 的目标选择逻辑，
  由两种后端分别提供候选目标、前缀命中和负载信息；补齐 Attention DP/EP 的 `load` 路由。
  `load` 按排队请求数、运行请求数和 KV 占用率计算负载分数，优先选择分数低的目标；
  具体统计口径与评分适配方案后续补充。
  **统一实例内部默认路由策略为 `load`。** 普通 DP、Attention DP/EP 的多副本场景，未显式指定
  `--dp-routing` 时默认使用 `load`；Attention DP/EP 支持 `load` 时，同步将默认策略切换为 `load`。
  用户显式指定 `round_robin` 或 `prefix` 时，按指定策略执行；完整推理服务以及 P、D 服务内部共用上述默认规则。
  底层继续复用现有执行调度：普通 DP 各模型副本独立推进，Attention DP/EP 的各 rank
  保持同一 EP 组的共同轮次与通信顺序，不把两种执行机制强行合并。
  实现：统一目标已确认，尚未实施；普通进程 DP>1 已支持并默认使用 `load`，
  Attention DP/EP 的 `load` 支持与默认切换仍待实现。
  验证：暂无统一接口及 Attention DP/EP `load` 的功能或性能通过结果，默认策略统一与显式覆盖尚待验收。
  下一步：明确公共接口、后端指标与队列适配；补齐 Attention DP/EP `load` 时同步切换默认，
  验证默认选择、显式策略覆盖、请求分配、并发取消和组内执行顺序。

</details>

<a id="rt-02"></a>

<details>
<summary>RT-02｜健康副本轮询与忙碌目标排队｜未验收</summary>

**当前状态（2026-11-27）**：实现：待核对；验证：待核对；验收：未验收。
**下一步**：核对两类后端与完整服务的覆盖。

服务级 Router 的健康轮询不等于实例内部普通 DP / Attention DP/EP 已统一。本轮不据局部代码判定整项完成。

原始需求与历史记录：

- [ ] **实例内部轮询策略对齐 vLLM Router：按健康副本选择，支持忙碌副本排队。**
  `round_robin` 在实例内部的健康副本中轮询，忙碌不作为排除条件；不健康副本退出候选集合。
  选定目标后，请求进入该目标对应的队列，由内部调度执行；健康与空闲分别表示服务可用性和执行状态。
  普通 DP 与 Attention DP/EP 统一此规则，保留各自内部执行和组内同步机制；完整推理服务以及 P、D 服务内部共同复用。
  记录日期：2026-11-24。状态：待实现。
  实现：要求已确认，尚未修改现有轮询行为。验证：无健康实例轮询、忙碌目标排队及不健康目标排除的验收结果。
  下一步：补充健康状态、候选集合和目标队列的适配方案。

</details>

## 推理服务监控指标与验收范围

2026-12-13 用户确认将以下四类指标列入[推理服务可观测性与性能监控](#推理服务可观测性与性能监控)。
建议用同一时间段的服务运行记录逐项核验，便于定位延迟上升或吞吐量下降的原因。

<a id="obs-01"></a>

**OBS-01｜推理性能**

首 Token 延迟（TTFT）从服务收到请求算到发出首个 Token。相邻 Token 间隔（ITL）按同一请求相邻输出 Token 的发送时间差计算。
用统计窗口内发出的 Token 总数除以窗口时长，核对输出吞吐量（Token/s）。只有一个输出 Token 的请求没有 ITL 样本。

<a id="obs-02"></a>

**OBS-02｜资源利用**

逐卡核对 GPU 利用率和显存占用。内存带宽注明测量对象、单位和采样区间。
估算值标记为 `estimated`，实际 GPU 显存带宽以 Nsight Compute 采集的硬件指标核验。

<a id="obs-03"></a>

**OBS-03｜缓存监控**

用同一 KV 页池的已用页数和总页数核对使用率。用首次请求和重复前缀请求核对命中率，
注明按请求还是按 Token 统计，并保留命中数和对应总数。

<a id="obs-04"></a>

**OBS-04｜调度监控**

按请求核对每段入队至获调度的等待时间，按同一时刻运行中的请求数核对并发数。
按实际抢占事件计次，区分首次排队与抢占后重新排队。

## Attention DP/EP 后续功能与优化

详细功能范围见 [独立功能清单](../docs/attention_dp_ep/IMPLEMENTATION_CHECKLIST.md)，当前状态见 [Attention DP/EP 汇总表](#attention-dp-ep-checklist)。
以下保留历史记录和原编号入口。

<a id="ep-09"></a>

<details>
<summary>EP-09｜固定 Split-K 专家 GEMM 评估｜未验收</summary>

**当前状态（2026-11-27）**：实现：未实现；验证：待验证；验收：未验收。
**下一步**：先明确固定归约，再验不变性与性能。

原始需求与历史记录：

- [ ] **评估保持批次不变性的固定 Split-K 专家 GEMM。**
  实现：仅记录优化方向，候选未实现；现有严格模式使用不拆分 K 的基线。
  验证：暂无 Split-K 候选的正确性、跨批次一致性或性能结果，现有 GEMM PASS 属于基线。
  下一步：明确固定拆分与合并顺序，先验证不变性，再测量完整开销和实际收益。

</details>

<a id="ep-10"></a>

<details>
<summary>EP-10｜MoE 按目标 rank 按需分发与回收（Eager 通信正确性）</summary>

功能范围、实现职责与验收条件已移至
[独立功能清单：EP-10](../docs/attention_dp_ep/IMPLEMENTATION_CHECKLIST.md#ep-10)。
当前状态见上方 Attention DP/EP 汇总表。

</details>

<a id="ep-11"></a>

<details>
<summary>EP-11｜按需分发的 CUDA Graph 与缓冲区生命周期</summary>

功能范围、实现职责与验收条件已移至
[独立功能清单：EP-11](../docs/attention_dp_ep/IMPLEMENTATION_CHECKLIST.md#ep-11)。
当前状态见上方 Attention DP/EP 汇总表。

</details>

<a id="ep-12"></a>

<details>
<summary>EP-12｜按需分发的正式模型生成对照</summary>

功能范围、实现职责与验收条件已移至
[独立功能清单：EP-12](../docs/attention_dp_ep/IMPLEMENTATION_CHECKLIST.md#ep-12)。
当前状态见上方 Attention DP/EP 汇总表。

</details>

<a id="ep-13"></a>

<details>
<summary>EP-13｜按需分发的通信量与端到端性能对比</summary>

功能范围、实现职责与验收条件已移至
[独立功能清单：EP-13](../docs/attention_dp_ep/IMPLEMENTATION_CHECKLIST.md#ep-13)。
当前状态见上方 Attention DP/EP 汇总表。

</details>

<a id="ep-14"></a>

<details>
<summary>EP-14｜Prompt 最多 2048 Token 的硬限制</summary>

限制现状、代码依据和待讨论边界见
[独立功能清单：EP-14](../docs/attention_dp_ep/IMPLEMENTATION_CHECKLIST.md#ep-14)。
2026-11-29 用户要求记录问题，修改方案待定；当前状态见上方 Attention DP/EP 汇总表。

</details>

<a id="ep-15"></a>

<details>
<summary>EP-15｜Prefill CUDA Graph 支持</summary>

现有 Decode Graph 边界、Prefill 功能目标与待设计范围见
[独立功能清单：EP-15](../docs/attention_dp_ep/IMPLEMENTATION_CHECKLIST.md#ep-15)。
2026-11-29 用户要求列入功能清单；方案待定，当前状态见上方 Attention DP/EP 汇总表。

</details>

<a id="ep-16"></a>

<details>
<summary>EP-16｜混合 Prefill/Decode 轮次的 Graph 协商差异</summary>

当前整组 Eager 行为、vLLM / SGLang 对照、待讨论方案及独立验收边界见
[独立功能清单：EP-16](../docs/attention_dp_ep/IMPLEMENTATION_CHECKLIST.md#ep-16)。
2026-11-29 用户要求记录差异；修改方案待定，当前状态见上方 Attention DP/EP 汇总表。

</details>
