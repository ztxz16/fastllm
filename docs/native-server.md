# C++ 推理服务

`fastllm-server` 直接链接 FastLLM 的 C++ 推理库。Python wheel 继续提供 `ftllm server` 命令。HTTP、Jinja 模板、分词、图像处理、调度提交、流式输出和 PD 网关均在原生进程中执行。

## 构建

原生服务与推理库应从同一修订构建。开启 `BUILD_NATIVE_SERVER` 时需要 CMake 3.24+、C++17 编译器和宿主机构建工具。首次配置会下载固定修订的 vcpkg 源码注册表，构建 Boost、curl（HTTPS 使用 OpenSSL）、zlib 和 ICU。服务静态链接这些第三方库；SentencePiece Unigram 使用自带 Protobuf 实现的固定版本源码。minja、nlohmann/json 和 stb_image 使用带 SHA-256 校验的头文件。Unix 构建主机需具备 git、curl、zip、unzip、Perl、make 和 pkg-config 等工具。部署时随服务安装对应的 FastLLM 推理库；HTTPS 使用目标系统的受信 CA 证书。

```sh
cmake -S . -B build-serving -DBUILD_NATIVE_SERVER=ON -DUSE_CUDA=ON \
    -DBUILD_TESTING=ON -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PWD/native-install"
cmake --build build-serving --target fastllm-server native_serving_protocol native_serving_inputs -j
ctest --test-dir build-serving -R native_serving_ --output-on-failure
cmake --install build-serving
```

同一构建目录会复用已编译的依赖。`VCPKG_DOWNLOADS` 可指向共享的源码下载缓存。隔离网络的构建可以通过 `FETCHCONTENT_SOURCE_DIR_FASTLLM_VCPKG` 指向预置的同一注册表（含宿主机 vcpkg 工具），用 `FETCHCONTENT_SOURCE_DIR_SERVING_SENTENCEPIECE` 和 `FASTLLM_SERVER_HEADERS` 指向预置的 SentencePiece 源码及三个头文件，并预先填充 vcpkg 所需下载。交叉编译须选择与编译器、架构、最低系统版本相匹配的静态 `VCPKG_TARGET_TRIPLET`。前端还需要目标平台支持 HTTP 和相应的推理后端。

CPU 构建使用 `-DUSE_CUDA=OFF`。使用 RDMA 时增加 `-DFASTKV_RDMA=ON`，安装 libibverbs 开发包，并在运行的机器上提供相应 provider 和设备。CUDA 架构、NCCL、NUMA 等选项沿用项目构建方式。

## 启动和协议

```sh
native-install/bin/fastllm-server /models/naive --model_name naive --tp 8 --ep 1 \
  --atype bfloat16 --kv_cache_dtype fp8_e4m3 --draft /models/draft --draft_tokens 7 \
  --dspark-tp-size 8 --max_batch 128 --tokens 73728 --host 0.0.0.0 --port 8080
```

支持位置参数或 `-p/--path`、`-t/--threads`、`--device`、`--moe_device`、权重和激活类型、Attention DP、prefix cache、chunked prefill 及其调度参数。连字符和下划线拼写均可。

| 入口 | 支持内容 |
|---|---|
| `POST /v1/chat/completions` | 多轮消息、thinking、自动工具调用、stop、流式及非流式输出、流式用量 |
| `POST /v1/responses` | 文本或有序输入项、工具结果、推理和文本事件、输出用量 |
| `POST /v1/messages` | system、内容块、工具调用及结果、thinking、SSE 和用量 |
| `POST /v1/embeddings` | 单条或批量文本、float 向量及 token 用量 |
| `POST /v1/embed`、`POST /v1/rerank` | 兼容 ftllm 的 inputs/normalize 和 query/texts/return_text |
| `GET /v1/models`、`/health`、`/ready` | 模型发现、探活和就绪状态 |
| `GET /v1/active_conversations`、`POST /v1/cancel` | 开启 `--dev_mode` 后按 conversation_id 查看和取消，网关覆盖全部健康 Decode 副本 |

`--api_key` 支持 Bearer 和 X-API-Key。请求准备线程数由 `--api_threads` 控制，默认 4 个。模型节点的 `--queue_limit` 同时限制等待准备和在途生成请求。默认至少 256，指定更大的 `--max_batch` 或 Decode 的 `queue_depth` 时随之提高，上限 65,536。显式设置 `--queue_limit` 优先。断连会取消对应 generation，慢客户端有独立的 SSE 写队列上限。

生成请求默认使用 CPU 分词缓存。带 `X-Session-ID` 或 `X-SMG-Routing-Key` 的请求按该标识查找历史。省略请求头时，按实际渲染文本查找公共前缀。相同文本可直接复用 token，文本有变化时只复用已确认安全的 added token 边界之前的部分。每个模型进程按需缓存，默认预算 256 MiB、最多 2,048 条，单条最多 8 MiB。用 `--tokenizer_cache_mib N` 调整预算，设为 0 关闭。媒体张量仍逐请求构造。分词缓存不消耗 GPU 显存，也不计入协议中的 KV 命中。

流式请求通过校验并提交引擎后即返回 SSE 响应头，等待输出时每 15 秒可收到一条注释心跳。`--request_timeout_seconds` 控制请求时限，单机默认 3,600 秒，PD 网关和模型节点默认 10,800 秒。部署描述中的 `router.request_timeout_seconds` 如有显式配置，统一覆盖网关和节点。省略每个 Decode 的 `max_inflight` 时，网关和 PD 均按 64 计算。`/v1/messages` 的 `input_tokens` 和 `cache_read_input_tokens` 分别统计本次处理及从 KV 缓存读取的输入 token。

首批生成模型适配 Naive 与 DeepSeek V4.1 的 HF 配置、ByteLevel BPE 和 Jinja 模板。新增协议可复用 `Request` 和 `Output` 对接同一个引擎，新增模态可扩展 `prepareMedia` 产生模型命名张量。DeepSeek 图像支持 PNG、JPEG、BMP、data URL 及 HTTP(S)；内部图床通过 `--media_host HOST` 显式指定。图片按请求独立计入内存和传输预算。自动设备规划、GGUF 启动、强制工具选择、结构化 schema 和通过 previous_response_id 延续响应等功能仍使用 Python 入口。第三方 checkpoint 的模板、分词和工具输出格式需要单独验收。

## PD 部署

每个进程使用同一份部署描述，节点名称沿用 `example/pd/deepseek_v41.json` 和 `example/pd/naive_n05.json`。在对应机器分别执行下列命令，路径、模型修订、节点 command、HTTP URL、RPC endpoint 与 transport 按部署环境填写。

```sh
native-install/bin/fastllm-server --deployment /etc/fastllm/cluster.json --node p0
native-install/bin/fastllm-server --deployment /etc/fastllm/cluster.json --node d0
native-install/bin/fastllm-server --deployment /etc/fastllm/cluster.json --node gateway
```

PD 部署文件的网关端口由 `router.port` 指定，默认 8000。顶层 `api_key` 用于网关的 `/v1` 请求鉴权。未设置或为空时兼容旧的 `router.api_key`。Prefill 节点可用 `max_requests_per_rank` 和 `max_new_tokens_per_rank` 设置每个 rank 的调度上限，用 `device_cache_bytes` 设置设备前缀缓存预算（字节），用 `cache_workers` 设置主机前缀缓存的工作线程数。

也可使用 `fastllm-server serve MODEL --pd_config node.json` 或 `--pd '{...}'` 启动单个 P/D 节点。网关按 Decode 健康状态、在途数和容量选路，X-Session-ID / X-SMG-Routing-Key 提供会话亲和。Decode 继续使用 FastKV 选择 Prefill、交接状态和处理取消。媒体输入须在两端使用支持媒体 RPC 的版本；包含图像的请求跳过纯文本前缀命中。text-only 请求沿用原有 FastKV 协议。

## 回归

```sh
python3 test/server/input_parity.py build-serving/server/native_serving_inputs /models/naive
python3 test/server/input_parity.py build-serving/server/native_serving_inputs /models/deepseek-v41
python3 test/server/http_contract.py http://localhost:8080 --model naive
python3 test/server/pd_parity.py http://standalone:8080 http://gateway:8080 --model vision --colors
python3 test/server/benchmark.py http://localhost:8080 native.jsonl --model naive --warmup 4
```

验收脚本是客户端，运行服务无需 Python。比较不同前端时固定引擎、checkpoint、并行布局、KV 类型、预热和语料。要求图文请求的贪心输出逐 token 一致时，还需对齐实际 prefill 分块。PD 在 Decode 端单独处理最后一个 prompt token，单机整段 prefill 在浮点舍入后可能选出不同的 token。benchmark 报告用户可见 SSE 的首 token 延迟、块间隔、实际用量和端到端吞吐。
