# 普通 DP 框架

普通进程 DP 通过多个完整模型副本并行处理请求。下图以 **DP=4、TP=1** 为例：
四个副本共享请求入口与 Python 路由，每个副本使用一张 GPU，独立持有原生协调器、
完整模型权重和 KV。副本创建见
[process_dp.py:63](../../tools/fastllm_pytools/process_dp.py#L63)。

## 框架图

![普通 DP 四个完整模型副本的分层框架](images/ordinary_dp_framework_20261129.png)

[查看原图](images/ordinary_dp_framework_20261129.png) ·
[图像生成记录](images/ordinary_dp_framework_20261129.prompts.json)

图中灰色实线表示请求与执行控制，绿色箭头表示输出 Token 和完成状态，
灰色虚线表示原生 KV 占用反馈。四个副本分别推进自己的请求。

## 分层职责

| 层级 | 职责 | 实现语言及调用边界 | 代码依据 |
| --- | --- | --- | --- |
| 入口与配置 | 选择进程后端、规划副本与 GPU 分配 | Python；模型工厂创建副本池 | [util.py:645](../../tools/fastllm_pytools/util.py#L645)、[parallel_config.py:256](../../tools/fastllm_pytools/parallel_config.py#L256) |
| 路由与队列 | 选择副本、固定请求归属、维护副本 FIFO 与执行位 | Python；在同一调度锁内登记预约 | [process_dp.py:168](../../tools/fastllm_pytools/process_dp.py#L168)、[process_dp.py:236](../../tools/fastllm_pytools/process_dp.py#L236) |
| 会话适配 | 启动独立原生协调器，传递请求及取消信号 | Python；通过 Unix socket 与 C++ 协调器通信 | [qwen3_process_session.py:186](../../tools/fastllm_pytools/qwen3_process_session.py#L186) |
| 原生控制 | 管理 worker 进程组，执行 Prefill、采样、Decode 和请求结束 | C++；将前向工作提交给 GPU worker | [process_group.cpp:829](../../src/distributed/process_group.cpp#L829)、[qwen3_generation.cpp:80](../../src/distributed/qwen3_generation.cpp#L80) |
| GPU 计算 | 执行模型层计算并使用本副本 KV | CUDA C++；由原生执行器管理计算与同步 | [qwen3_layer.h:85](../../include/distributed/qwen3_layer.h#L85)、[qwen3_layer.h:89](../../include/distributed/qwen3_layer.h#L89) |
| 负载反馈 | 校验原生 worker 的 KV 页统计，更新路由负载快照 | Python；使用原生统计，不以请求长度代替页占用 | [tp_load.py:8](../../tools/fastllm_pytools/tp_load.py#L8)、[process_dp.py:155](../../tools/fastllm_pytools/process_dp.py#L155) |

当前 Python 层承担服务侧副本管理、预约和会话适配，便于复用正式文本、HTTP 与流式入口；
模型前向、采样及生成循环由原生执行链完成。两层通过会话协议衔接。

## 路由与请求生命周期

普通进程 DP 支持三种路由策略，默认使用 `load`，默认值见
[parallel_config.py:50](../../tools/fastllm_pytools/parallel_config.py#L50)。

| 策略 | 副本选择方式 |
| --- | --- |
| `round_robin` | 按轮转顺序选择副本 |
| `prefix` | 按 Token 前缀可复用长度选择副本；要求启用前缀缓存 |
| `load` | 按等待数、运行数和原生 KV 使用率计算分数，选择分数最低的副本 |

策略选择见 [process_dp.py:168](../../tools/fastllm_pytools/process_dp.py#L168)，
前缀缓存配置约束见 [parallel_config.py:141](../../tools/fastllm_pytools/parallel_config.py#L141)。

三种策略均在选定副本后登记预约并进入该副本 FIFO。每副本最多一个活动请求，
队首请求在副本空闲时获得执行位；生成或流式请求结束并完成清理后归还执行位。
相关逻辑见 [process_dp.py:236](../../tools/fastllm_pytools/process_dp.py#L236)、
[process_dp.py:272](../../tools/fastllm_pytools/process_dp.py#L272)。

`load` 使用以下评分：

```text
分数 = 等待数 + 运行数 + 6 × 等待数 × max(0, KV 使用率 − 0.5)
```

KV 使用率来自原生 worker 的总页数与空闲页数，取副本内各 worker 的最大占用比例；
图示 TP=1 时，每副本对应一个 GPU worker。计算与校验见
[process_dp.py:155](../../tools/fastllm_pytools/process_dp.py#L155)、
[tp_load.py:8](../../tools/fastllm_pytools/tp_load.py#L8)。

## 文件与版本

本目录包含说明、PNG 框架图及内置图像生成工具的提示记录：

```text
docs/dp/
├── README.md
└── images/
    ├── ordinary_dp_framework_20261129.png
    └── ordinary_dp_framework_20261129.prompts.json
```

图文依据 2026-11-29 当前工作区静态代码整理，行号对应该次快照。
图示表达架构和职责边界，不代表编译或 GPU 测试验收结果。
