# Mistral 5 Nano 推理与服务

支持 [NemoChonk Nano 95B A7B Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) 的原始四分片权重。可用 `ftllm mistral5`、`ftllm chat`、Python 和 `ftllm server`。CUDA 后端支持全驻留、主存专家缓存、KV 分层、并发弹性借页、前缀复用和双卡张量并行。计算在 GPU，主存保存冷数据。

单请求推荐先试 `--mtp 3 --draft_min_p auto`，多请求优先试 `--max_batch 4 --mtp 0`。Prefill 自动选择 CUDA 路径，无需额外参数。更新到 Nano 原生接口 v3 时，请同步更新 Python 包并重新编译 `fastllm_tools`。

## 使用

Linux CUDA 构建，工具包 12.0 及以上，SM70 和 SM75 用 CUDA 12 分别指定单一目标架构构建，SM80 及以上走 BF16 路径。双 RTX 2080 Ti 混推使用 CUDA 12.8 和 `-DCUDA_ARCH=75`。原有 SM120 测试使用 Ubuntu 24.04 和 CUDA 13.5。SM80 只做了编译检查。以下示例面向 RTX PRO 5000 72GB，其他架构相应调整 `CUDA_ARCH`。模型目录需要 `params.json`、`consolidated-00001-of-00004.safetensors` 到 `consolidated-00004-of-00004.safetensors`。文本输入还需要 `tekken.json` 和支持该模板的 `mistral-common`，实测版本为 `2.0.0rc1`。

```bash
cmake -S . -B build -DUSE_CUDA=ON -DCUDA_ARCH=120 -DUNIT_TEST=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target fastllm_tools mistral5_nano_test mistral5_nano_sampling_test -j 8
export PYTHONPATH="$PWD/build/tools:$PYTHONPATH"
python -m ftllm.cli mistral5 "$MODEL" "用 Python 写一个字符串反转函数。" \
    --device 0 --max-context 8192 --max-new-tokens 2048 --reasoning-effort low
```

安装了这次构建的 Python 包后也可用 `ftllm mistral5`。推理强度可选 `low`、`high` 和 `max`，省略时沿用 tokenizer 默认值。输出包含思考分隔符，思考也消耗生成预算。建议代码审查先用 `low`。对 1K 审查样本，默认设置在 4,096 个输出 token 内未完成回答。

```python
from ftllm.mistral5 import Nano

with Nano("/data/NemoChonk-Nano", device=0, max_context=8192) as model:
    print(model.chat("23 + 19 等于几？", max_new_tokens=256, reasoning_effort="low"))
    # Token ID 输入可跳过分词依赖。每次 generate 都重置上下文。
    print(model.generate([1], max_new_tokens=8, eos_id=None))
```

输入长度加最大输出长度减一不能超过 `max_context`。默认预分配全部 KV 和专家。要在显存受限时使用主存，可显式指定规划预算。

```bash
python -m ftllm.cli mistral5 "$MODEL" "检查这段代码是否有竞态。" \
    --max-context 524288 --kv-resident 16384 --gpu-budget-mib 32768 --reasoning-effort low
```

| 参数 | 含义 |
|---|---|
| `--gpu-budget-mib` | 默认为 0，单卡按指定槽数直接分配，双卡张量并行按两卡空闲显存分别规划。正数时取预算和启动时空闲显存的较小值，扣除固定权重、KV、索引、快照、工作区、缓存元数据及 1 GiB 运行时预留，再选每层可放下的最大槽数。低于每层 10 个槽位时报错。驱动、图和其他进程实际占用会变化，预算只用于规划。 |
| `--expert-slots` | 每层专家槽数上限，10 至 512，默认 512。若基础槽数不足 512，主存额外保存 44.625 GiB 的原始打包专家。请确保可以注册相应锁页内存。 |
| `--kv-resident` | 每个稀疏层常驻显存的 KV 前缀长度，默认 0 代表全长。8 层 KV 合计每位置 8 KiB，超出前缀的部分分配在主存。索引始终在显存，每位置另占 2 KiB。 |

启用前缀缓存时，每个请求槽保留最近一个完整 64-token 分块边界的 GDP 状态、卷积历史和位置，约 27 MiB，KV 和索引保留原位。设置 `prefix_records` 后还可把完整快照保存在主存，并按 LRU 淘汰。恢复时选择能逐项匹配的最长已有快照，保留最后一个输入 token 走 Decode。MTP 额外匹配下一 token，避免复用错误的移位草稿输入。每个请求只在末尾保存一次，任意公共前缀不一定命中。

```python
from ftllm.mistral5 import Nano

code = "def append_item(item, items=[]):\n    items.append(item)\n    return items"
with Nano("/data/NemoChonk-Nano", max_context=6144, gpu_budget_mib=32768,
          kv_resident=1000, prefix_cache=True, prefix_records=8) as model:
    prompt = model.encode_chat("审查下列代码。\n" + code, reasoning_effort="low")
    model.generate(prompt, max_new_tokens=64)
    model.generate(prompt, max_new_tokens=64)
    print(model.stats)
```

`base_slots` 表示满上下文时每层可用槽数，`expert_slots` 表示当前容量，加载后首次推理前为短请求上限。`hits` 和 `misses` 是混推缓存累计计数，同批重复缺失只计一次载入。全驻留时绕过缓存。`reused_tokens` 是最近一次新请求复用的长度。`elastic` 表示可否向 KV 借用空间。`gpu_bytes` 和 `host_bytes` 按会话直接分配的字节统计，双卡为两卡合计，不含 CUDA 上下文、库、图及临时调试内存。

## OpenAI 服务与多卡

```bash
python -m ftllm.cli server "$MODEL" --model_name nano --host 127.0.0.1 --port 8000 \
    --device cuda:0 --max_batch 4 --max-context-length 8192 --kvmem 1024 --mtp 0
```

使用项目原有的服务依赖和支持该检查点的 `mistral-common`。图像请求还需要 Mistral Common 的 OpenCV 依赖，可安装 `mistral-common[opencv]`，无桌面环境也可在现有版本上补装 `opencv-python-headless`。图像预处理使用 NumPy 和 Pillow，Pixtral 视觉塔使用原生 CUDA，不依赖 PyTorch。通过 `params.json` 和 `tekken.json` 自动识别。服务默认推理强度为 `low`，每个请求生成一个候选。单卡默认一个槽，多副本默认每卡一个槽。

| 功能 | 使用方式和限制 |
|---|---|
| 请求协议 | 支持 `/v1/models`、`/v1/chat/completions` 和 `/v1/responses`，包括 SSE。支持贪心及 temperature、top-k、top-p 采样。采样支持 GPU 拒绝采样、动态 MTP 与合批。未实现约束式 JSON Schema 解码、重复惩罚、Anthropic、嵌入和重排。 |
| 工具 | 使用 Tekken 模板和控制 ID。支持 auto、none、required、指定函数、调用 ID 和结果回传。流式输出在参数形成完整 JSON 对象后发送工具项。校验函数名及参数对象，不验证所有 schema 字段。工具由客户端执行。 |
| 图像 | 在 user 内容列表中放入 `image_url`，URL 使用 `data:image/png;base64,...` 等内联数据。按需加载 BF16 Pixtral 视觉塔，图像请求关闭前缀缓存。需在文本规划预算以外给视觉塔和图像工作区留出显存。 |
| KVMem | 共用 `--kvmem`、`set_kvmem` 和 `KvMemConfig` 配置。可传正整数或 `'{"max_tokens":8192,"resident_tokens":1024,"host_mib":"auto","prefill_tokens":512}'`。独立预留每个请求的冷热 KV，主存预算覆盖所有副本的冷行。KVMem 默认分块上限为 4,096，`prefill_tokens` 范围为 64 至 4,096，步长为 64。Nano 使用独立运行时管理逐位置稀疏索引和分层搬运，不走 Qwen4 的 QSA 换页实现。通用 sink、recent 和 retrieval 参数不改变原生 Top-2048。 |
| 容量 | 推荐显式指定 `--max-context-length`。单独启用 KVMem 时最大长度可达 1,048,576，每个槽的索引和主存成本按上限分配。`--tokens` 限制总容量，Nano 将它平均分给各请求槽，槽间不能动态借用。`--auto_gpu_memory_limit 32g` 指定每 GPU 规划上限。多个槽的 KV 按时间位置交错存储。可借空间由所有槽中占用最深的位置决定，写入前会计入本轮的全部验证行。 |
| 前缀 | 服务默认每副本最多 8 条主存快照、512 MiB，分别由 `--prefix_cache_snapshot_max_records` 和 `--prefix_cache_l2_bytes` 设置。任一设为 0 仅保留槽内快照。`--prefix_cache false` 关闭全部。负载相同时优先把重复输入路由到对应槽，实际复用量见 `usage.prompt_tokens_details.cached_tokens`。不同副本不互传状态。 |
| 批处理 | `--max_batch` 控制所有副本的总请求槽数。每个副本共享权重、专家和临时工作区。预填充队列按到达顺序一次取最多 4 条请求。解码时按运行时返回的 `Nano.decode_width` 合批，符合条件的单卡可达 64 路。MTP、显存预算、分层和硬件会影响可用宽度。预填充与解码各自调度，取消请求后等待在途计算完成再复用槽位。 |
| 多卡 | `--device cuda:0,1` 每卡加载一个完整副本。显存不足时可用 `--device cudapp=0,1` 把同一模型按 20 + 20 块切开，传递残差及待写回更新，支持批量 Decode。分层路径按顺序执行两段。`--tp 2` 或 `--tp 0,1` 启用下述张量并行。 |
| MTP | `--mtp 1` 至 `--mtp 3` 复用原生单层草稿，默认 0。目标模型一次验证多行，拒绝时恢复 GDP 和卷积状态、截断 KV，按已接受的目标隐状态重建草稿。支持混推、副本和张量并行，不支持与双卡分层叠加。草稿 KV 全量驻留显存。 |

### 双卡张量并行、动态 MTP 和弹性专家

下面的配置在 PRO5000 B 上同时测试了四路服务、双卡分片、动态 MTP 和专家借页。规划预算按每卡计算，实际用量还受 CUDA、图及视觉塔影响。全驻留且无需借页时可去掉预算参数。

```bash
python -m ftllm.cli server "$MODEL" --model_name nano --host 127.0.0.1 --port 8000 \
    --tp 0,1 --tp-backend nccl --max_batch 4 --max-context-length 13312 --auto_gpu_memory_limit 35420m \
    --mtp 3 --draft_min_p auto
```

- [张量并行](../src/models/mistral5/tensor_parallel.cuh) 仅支持两卡。`--tp-backend auto` 默认优先使用双向 CUDA P2P，硬件未报告双向访问时切换到 NCCL。若硬件报告支持双向访问但驱动拒绝启用，自动模式改用锁页主存中转。可用 `--tp-backend nccl` 强制使用 NCCL 或 `--tp-backend p2p` 强制直连。显式选择失败时会报错。不可与分层同开。目标模型的路由专家 W1、W2 和词表头按输出行分片。两卡在 W1 后交换 BF16 激活，W2 后在主卡拼接输出，保留每行 FP32 归约顺序。Prefill 时两卡共享路由排列，按偏移量读取各自的本地激活。独立命令用 `ftllm mistral5 "$MODEL" "你好" --device 0 --tensor-device 1 --mtp 3 --draft-min-p auto`。
- 双 SM75 直连且副卡显存充足时，副卡还承担 GDP 的 K 投影、部分共享和稠密 FFN 计算，以及长文预填充的部分索引计算。主卡保存 KV 和草稿块。目标与草稿共享词表头。SM75 上的词表分片按 256 个权重一组无损打包，超出编码范围的组保留原始 BF16。如果连同行索引不能节省显存，整个分片仍用 BF16。
- `--draft_min_p 0` 按固定步数起草，正数按草稿最高概率截短，全批取共同宽度，至少保留一步。`auto` 复用 [AdaptiveDraftWindow](../include/utils/adaptive_draft.h)，分别统计每种并发数的耗时和接受情况。单路也会比较普通解码和 MTP 每个已提交 token 的耗时。预热后，普通解码占优时每 5 轮重试 MTP，MTP 占优时每 64 轮重测普通解码。两至四路仍每 32 轮重测另一条路径。普通解码期间继续补写草稿 KV，随后可以恢复推测。每路独立提交、回滚和退出。
- 同一主卡分配中，目标 KV 和专家从两端相向增长。TP 在 28 层各增加一个专家共需要主卡 44.625 MiB，副卡为对应分片预留空间。服务在请求结束或取消且 GPU 工作完成后归还未用的 KV。已有主存快照时可以回收整个槽，没有主存备份的设备前缀会继续保留。若驻留 KV 太小或专家已满，借页不会启动。
- Python 使用 `Nano(..., tensor_device=1, max_batch=4, mtp=3, draft_min_p="auto")`。`speculate_batch(lanes, limit=None)` 按传入的槽顺序返回每路确认的 token 列表。`mtp_batches[(并发数, 草稿步数)]` 记录轮数，步数为 0 表示该轮使用普通解码。手动管理并发槽时用 `release_lane(lane)` 结束序列。

### 采样与拒绝验证

```python
from ftllm.mistral5 import Nano

with Nano("/data/NemoChonk-Nano", device=0, tensor_device=1, tp_backend="nccl",
          mtp=3, draft_min_p="auto", max_batch=4) as model:
    print(model.tp_backend)
    print(model.chat("检查这个排序算法的边界情况。", temperature=0.8, top_k=20, top_p=0.95))
    print(model.accepted, model.drafted, model.mtp_batches)
```

- `ftllm mistral5` 支持 `--temperature 0.8 --top-k 20 --top-p 0.95`。HTTP 在请求体传 `temperature`、`top_k`、`top_p`。默认温度 0，正温度开启采样，`top_k=0` 使用全词表。`do_sample=false` 强制贪心。惩罚参数只接受中性值，即 `repetition_penalty=1`、`frequency_penalty=0` 和 `presence_penalty=0`。Python 手动合批时，`speculate_batch(lanes, sampling=[...])` 和 `decode_batch(lanes, sampling=[...])` 按传入的槽顺序接收每路的 `(temperature, top_k, top_p)`。
- [Nano 采样](../src/models/mistral5/mtp_sampling.cuh) 复用 [Qwen4 CUDA 草稿采样与拒绝验证内核](../src/devices/cuda/fastllm-cuda-mtp.cu)。草稿从温度缩放后的全词表分布 q 采样并保存 logits、归一化常数和实际 token。目标分布 p 按 Nano 的普通采样顺序先 top-k 再 top-p。提议 x 以 `min(1, p(x) / q(x))` 接受。首次拒绝时从归一化的 `max(p - q, 0)` 补采一个 token，全接受时从下一行目标分布抽取一个额外 token。自动模式按草稿分布的峰值决定宽度，贪心和采样分别记录耗时。
- 两卡在词表投影后合并 FP32 logits，采样和验证在主卡执行。NCCL 模式使用分组收发传递路由、激活和词表分片。借页时同步换入计划，两张卡分别读取主存中的权重分片。NCCL 自行选择物理传输通道。无需新增环境变量。
- 草稿分布缓存按最大合批数和草稿步数计入规划。验证临时空间按需分配，最多 16 行的两个 FP32 词表缓冲区合计 32 MiB，各宽度复用。NCCL、采样库和 CUDA 图的额外开销未逐项计入 `gpu_bytes`。调整底层接口后需一起更新 Python 包和 `fastllm_tools`。

## 从 Qwen4 迁移的优化

| Qwen4 改动 | Nano 实现与边界 |
|---|---|
| `830ed1d`、`8f6e97c`、`490e391` 的专家分组、固定归约及共享分支融合 | [按专家分组](../src/models/mistral5/grouped.cuh)，每组最多 32 行共享一次 MXFP4 读取和解包，尾组按实际行数计算。先处理驻留专家。W1 和 W2 共用排列，按原 Top-10 顺序写回。共享 FFN 的激活和分组舍入合并。完整 Prefill 分块预热后复用 CUDA 图，小于 64 槽的混推缓存及尾块直接执行。 |
| `d2460d2`、`c105be1`、`6605dd9` 的专家回放、全驻留切换与弹性规划 | [缓存](../src/models/mistral5/cache.cuh) 复用公共 GPU LRU 和主存映射。专家的两组矩阵、缩放共用一个记录。28 层各加一个专家占 89.25 MiB，等于 11,424 个位置的 KV。专家池和常驻 KV 在同一分配中相向增长。按本次输入结束位置先回收再写 KV，回到全驻留时恢复专家 ID 与槽号一一对应。全驻留图跳过 LRU 及搬运。 |
| `5640965`、`c119133`、`6498dcc`、`6efcac6` 的索引、分块取数、前缀与主存复用 | [稀疏注意力](../src/models/mistral5/attention.cuh) 保留 Nano 的逐位置 Top-2048。限制长图打分网格，按实际位置循环。首个请求槽的 8 个稀疏层合并分配主存，冷行按 8 个查询一组取回，16 个头共享 16 MiB 暂存区。 |
| 分块与预算 | [会话规划](../src/models/mistral5/nano.cu) 根据上下文容量、专家槽数和分层方式选择分块，默认上限 4,096 行。`gpu_budget_mib` 约束显存规划，单卡指定预算仍允许较大分块。需固定 64 行时可在 Python 中传 `prefill_tokens=64`。 |

现有 SM120 仿 MegaMoE 的 [MXFP4 EP 路径](../src/devices/cuda/moe/fastllm-mxfp4-ep-generic.cu) 要求 MXFP8 激活和门控双投影。Nano 使用 512 个专家、Top-10、768 → 4096 → 768 单上投影及 ClampedReLU²。这里复用按专家分组及排列的思路，保留原始 E2M1 和每 32 列 E8M0 缩放。Prefill 的 Tensor Core 路径在寄存器中展开权重，每组最多 32 行共享，尾组不超过 16 行时使用更小的块，BF16 乘法、FP32 累加，没有添加激活量化。它改变了归约顺序，不保证逐项一致。

## Decode 融合

[执行顺序](../src/models/mistral5/nano.cu) 按 [参考实现](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3) 的 72 个子层组成 40 个块。每个块开头将前一分支的残差写回和当前分支的读取合并，因此计数需要按整条执行链理解。

| 块类型 | 块数 | 每块 kernel，位置数 ≤ 2,048 | 每块 kernel，位置数 > 2,048 |
|---|---:|---:|---:|
| GDP | 8 | 4 | 4 |
| GDP + Dense FFN | 4 | 8 | 8 |
| GDP + MoE | 20 | 8 | 8 |
| 稀疏 MQA + MoE | 8 | 10 | 12 |
| 末端残差读取、词表投影、argmax | 1 | 3 | 3 |
| **合计** | | **307** | **323** |

- [GDP 和残差](../src/models/mistral5/kernels.cuh) 将三路残差、双读取和归一化放在同一次启动中。输入投影同时处理卷积、路由和降维。每个头的递归状态在寄存器中完成衰减、三次更新、门控和归一化。独立线程块并行完成 Top-10。
- [MoE](../src/models/mistral5/experts.cuh) 直接读取 MXFP4 E2M1 权重和 E8M0 分组缩放。路由专家的上投影和混合器输出共用一次启动，下投影和共享专家的上投影共用一次启动。随后合并加权归约、归一化与共享激活量化，最后并行输出两路投影。
- [稀疏注意力](../src/models/mistral5/attention.cuh) 在 2,048 个位置以内直接使用全部有效行。超过阈值后增加索引打分和一次基数 Top-K，分数相同优先选择较早的位置。16 个头共享选位。短图、长图分别捕获。

## Prefill 实现

- [分块和首词投影](../src/models/mistral5/nano.cu) 按上下文容量和 KVMem 配置限制块大小。未分层、无需写入中间快照且剩余输入能放入一块时，主模型合并最后一行，只对该行做词表投影。MTP 只为已有后继 token 的输入写入草稿 KV。
- [GDP 和稠密投影](../src/models/mistral5/prefill.cuh) 在准备输入时并行完成卷积。递推内核预取后续输入，保持状态更新顺序，满足全驻留和工作区条件时让 GDP 与路由专家在不同流上重叠执行。
- [权重布局](../src/models/mistral5/weights.cu) 对适用的 MXFP8 投影逐元素校验可逆性，校验通过后释放原始矩阵。无法无损打包的权重保留原精度。支持的 SM120 构建可用 cuBLASLt 加速大矩阵，图捕获前准备相应计划。专家从原始 MXFP4 读取。
- [稀疏注意力](../src/models/mistral5/attention.cuh) 每 64 行复用打分和归约工作区，16 个查询头共享 KV。softmax 的分母与输出使用 FP32 累加，权重拆成 BF16 主值和残差两次乘 V。读取主存冷行时分批搬运。

## NCCL 和拒绝采样实测（历史版本）

PRO5000 B，RTX PRO 5000 72GB，使用此前的严格精度路径，1K / 4K 代码审查输入。单请求容量 6,144，关闭前缀复用。正温度配置为 `temperature=0.8, top_k=20, top_p=0.95`，预热后直接计时首 token 之后的 64 个输出，三轮中位数。随机生成的内容和接受率会变化。

| 部署 | 普通采样 tok/s，1K / 4K | 动态 MTP 拒绝采样 tok/s，1K / 4K |
|---|---:|---:|
| 单卡 | 110.3 / 108.9 | 165.0 / 166.1 |
| 双卡 NCCL | 109.2 / 107.7 | 199.6 / 160.9 |

贪心条件下用生成 65 个与 1 个 token 的配对耗时差测动态 MTP，P2P 为 208.2 / 182.7 tok/s，NCCL 默认传输为 202.1 / 179.1 tok/s。用 `NCCL_P2P_DISABLE=1` 单独检查 NCCL 关闭直连传输的情况，结果为 199.6 / 178.5 tok/s。此机器具备 P2P 能力，未在物理上缺少 P2P 的机器实测。

每卡 35,420 MiB 规划、四槽、容量 13,312、NCCL、三步动态 MTP 时，每层基础专家槽为 504。短请求可扩至 512，4K 请求进入后降到 510。首步 logits 与单卡严格基线逐项一致。四路测试还覆盖了不同温度、top-k、top-p、贪心混批、独立停止和恢复。随机输出用逐步回放检查目标候选集，另用合成分布检验拒绝采样概率。

### 四路流式服务（贪心，早期版本）

本机 HTTP，`--max_batch 4 --max-context-length 8192 --kvmem 1024`。四个请求各输入 1,028 个 token，输出 65 个。每组预热一次，再连续跑四轮，四路均命中 1,024 个前缀位置。表中为每轮 260 个输出除以整组墙钟耗时的中位数，包含尾部 Prefill、调度和传输。

| 部署 | 普通合批 tok/s | 固定两步 MTP tok/s | 动态 MTP tok/s |
|---|---:|---:|---:|
| 单卡 | 282.1 | 156.6 | 267.7 |
| 双卡 TP | 293.7 | 未测 | 279.9 |

在这个四路负载上，动态策略比普通合批低约 5%。固定四路可优先用 `--mtp 0`，单路与多路混合时可用 `--mtp 3 --draft_min_p auto`。该结果只覆盖这组贪心请求。

## 默认 Prefill 与 vLLM 单卡对照

PRO5000 B 的同一块 RTX PRO 5000 72GB，CUDA 13.5，SM120。两个引擎使用相同的代码审查输入 ID、6,144 上下文、单请求、全驻留专家和贪心生成，关闭前缀缓存。vLLM 使用 Mistral 分支和 SM120 适配，启用融合 GDP、b12x 和 Humming W4A16。

每档预热后交替测五轮，每轮分别生成 1 个和 65 个 token。TTFT 取单 token 请求墙钟耗时中位数，包含词表投影和首个输出，排除加载、分词和网络。Decode 取 64 除以配对耗时差的中位数。复测先后重启两个引擎，沿用相同设置。

| 引擎 | 1K TTFT (ms) | 4K TTFT (ms) | 1K Decode (tok/s) | 4K Decode (tok/s) |
|---|---:|---:|---:|---:|
| vLLM | 99.98 | 330.45 | 103.66 | 102.36 |
| FastLLM 默认 | 96.73 | 318.55 | 111.71 | 109.48 |
| FastLLM 动态 MTP 3 | 97.56 | 320.67 | 172.52 | 160.83 |
| vLLM 复测 | 97.81 | 329.56 | 103.43 | 102.42 |
| FastLLM 默认复测 | 96.85 | 319.61 | 111.63 | 109.30 |

- 关闭 MTP 时，1K / 4K 的 TTFT 首次比 vLLM 低 3.2% / 3.6%，复测低 1.0% / 3.0%。1K 差距较小，结果只代表这两条单请求输入。上轮优化版同机为 107.46 / 366.12 ms。
- 另在同型号卡上用 Nsight Systems 记录 4K 请求，共 2,711 个 kernel。路由专家累计 119.28 ms，GDP 递推 71.97 ms，稀疏注意力主计算 27.34 ms，72 次 MXFP8 投影 19.75 ms。各流有重叠，耗时不能直接相加。
- 本配置单卡会话的 `gpu_bytes` 约为 56.3 GiB，动态 MTP 3 约为 58.2 GiB。关闭 MTP 时比上轮优化版增加约 1.14 GiB，比原严格基线增加约 2.15 GiB。该统计不含驱动和库的额外占用。
- 两条输入开关动态 MTP 的首步 262,144 个 logits 逐项相同，每档五轮的 65 个贪心输出一致。与旧严格基线相比，首步 logits 余弦相似度为 0.926 / 0.970，分别从第 28 / 58 个输出开始分歧。跨分块和跨引擎不保证逐项相同。
- 容量改为 16,384 后，动态 MTP 生成到 EOS 分别用了 4,183 / 6,781 个 token。两次代码审查均拒绝补丁，指出 GDP 衰减时序错误并给出回归测试建议。单独使用 `low` 推理强度时分别生成 1,563 / 1,370 个 token，同样拒绝补丁。尚未验证通用任务准确率。

### 历史容量对照

将 4K 输入重复四次，实际输入 16,384 个 token。单卡每档各测一次冷请求和一次重复请求，重复时命中 16,320 个位置。首 token 包含 logits 回读，Decode 直接计时后续 64 步。所有配置的首步 logits 和 65 个输出 ID 一致。512K 表示分配容量，未测满 512K。

| 容量及配置 | 冷请求首 token s | 重复请求首 token ms | 冷请求 Decode tok/s |
|---|---:|---:|---:|
| 17,408，全驻留，普通解码 | 9.799 | 60 | 109.55 |
| 512K，常驻 KV 8K，专家全驻留，两步 MTP | 10.868 | 74 | 133.36 |
| 512K，常驻 KV 8K，32 GiB 规划每层 205 槽，两步 MTP | 36.347 | 151 | 97.11 |

### Prefill 性能对照（历史测量）

相同的代码审查输入，要求检查把 GDP 衰减从第一个子步移到最后一个子步的影响。下表是迁移早期的单卡数据，未开启推测解码和前缀复用。每组预热后测五轮，排除加载、分词和网络。首 token 为单 token 请求耗时中位数。Decode 取 64 除以生成 65 个与 1 个 token 的配对耗时差的中位数。vLLM 使用 Mistral 分支 `16916ca` 和 SM120 适配，路由专家使用 Humming W4A16。

| 实现 | 首 token ms，1K / 4K | Decode tok/s，1K / 4K | Decode 每步 kernel，1K / 4K |
|---|---:|---:|---:|
| FastLLM（当时的 Prefill 优化版） | 569 / 2,404 | 112.8 / 110.7 | 307 / 323 |
| vLLM 兼容基线 | 103 / 347 | 78.7 / 77.9 | 1,363 / 1,363 |
| vLLM 融合 GDP + b12x | 99 / 337 | 107.6 / 106.2 | 915 / 915 |

Nsight Systems 测得 FastLLM 的 4K Prefill 含首 token 共 27,371 个 kernel，路由专家累计 1,524 ms，同机 vLLM 融合版为 92.8 ms。按内核符号归类，跨引擎的融合范围不同。后续 FastLLM 将 GDP 和卷积从 309.5 ms 降至 187.2 ms，主要差距仍在专家计算。SGLang 在测试环境中未能运行该检查点，未获得对照数据。

## 回归与精度边界

```bash
ctest --test-dir build -R '^mistral5_nano(_sampling)?$' --output-on-failure
for tool in memcheck synccheck racecheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 7 build/mistral5_nano_test
done
compute-sanitizer --tool memcheck --error-exitcode 7 build/mistral5_nano_sampling_test
PYTHONPATH=build/tools python -m unittest discover -s test/basic -p test_mistral5_nano.py
PYTHONPATH=build/tools python test/basic/test_mistral5_nano.py "$MODEL" --chat --hybrid --elastic --runtime --wide 16
# 双卡时加 --peer 1。启动上文的 server 后，另开终端执行
python test/basic/test_mistral5_nano_server.py --url http://127.0.0.1:8000/v1 --model nano --images --concurrency 16
```

[采样测试](../test/basic/test_mistral5_nano_sampling.cu) 用四路合成分布各跑 2,048 次，检查接受率、残差分布、全接受奖励、不同温度、过滤顺序和跨槽隔离。[无权重测试](../test/basic/test_mistral5_nano.cu) 对照 CPU 检查 Top-K 并列顺序、路由偏置与归一化、索引缓存、MXFP4 打包、分组专家及 GDP 状态。另检查 MXFP8 打包后能逐项还原已舍入的测试输入，并对照稀疏注意力参考结果（本次相对 L2 误差为 3.38×10⁻⁶）。两项无权重测试均通过 memcheck，基础内核另通过 synccheck 和 racecheck。[权重测试](../test/basic/test_mistral5_nano.py) 对照直接执行与图回放，覆盖命中 64 个 token 的前缀后扩展至 2,048、64 和 512 行分块边界、2,048 到 2,049 切换、长短请求重置、非法输入及可选的模板问答。`--hybrid` 对照分层 KV、前缀失效和专家换入。`--runtime` 对照混合长度和乱序合批。`--peer 1` 同时测试双卡分层与张量并行，配合 `--elastic` 还会强制使用 NCCL 跑动态 MTP、采样和借页组合回归。`--elastic` 分别使用 56,442 和 59,000 MiB 规划预算及 13,312 的容量，验证单槽、四槽 MTP、512 与 511 槽切换、释放及主存快照恢复，需要足够的空闲显存和主存。

### 早期版本精度对照

- 六组真权重样本在相同分块下，图回放与逐层调试执行的末 token logits 逐项相同。与 vLLM 兼容基线的 eager 结果相比，五组前 8 个输出 ID 相同。一组合成的六 token 输入首个输出不同。1K 和 4K 审查输入首步 logits 余弦相似度分别为 0.774 和 0.958。
- 同一输入改变 Prefill 切分后，14 组长度中 63 和 2,113 两组首选 token 改变。五轮固定切分的 65-token 原生输出一致，vLLM 基线两种长度各有至少一轮与原生 65 个 token 全部匹配。尚未证明跨后端数值等价或长上下文准确率。
- 单独用 `low` 重跑代码审查，两档都生成了完整的 REJECT、衰减顺序分析和回归测试建议，分别用 1,436 和 1,107 个输出 token（含 EOS）。该检查与上表的固定长度性能测试分开运行。
