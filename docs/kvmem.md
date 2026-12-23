# KVMem（实验性，默认关闭）

KVMem 的缓存策略由模型决定。Qwen3/3.5 用有界 GPU 热缓存和主机 KV 保存长上下文。Qwen3/3.5 超过 GPU 常驻预算后，注意力只访问 sink、最近上下文和检索到的旧页。这会改变模型输出；KV 字节的无损换页不代表稀疏注意力与完整注意力等价。

Qwen3/3.5 适配支持单卡 CUDA 普通解码，以及 Qwen3.5 的 DFlash/MTP 推测解码。支持 head_dim 为 128/256 的 FP16/BF16 MHA/GQA，KV 可沿用计算精度，也可用 `--kv_cache_dtype fp8_e4m3`。FP8 只在写入 KV 时舍入一次，换页直接搬运原字节，检索索引仍使用 FP32。启用后目标模型使用单请求 eager 路径并关闭历史/prefix 缓存；尚不支持 TP、多模态、滑窗注意力或带位置偏置的目标注意力。未传入配置时，原有缓存、CUDA Graph、融合算子和推测解码路径保持原样。

## 回收 Muse Glimmer 的局部窗口

Muse Glimmer 在单卡 CUDA 上使用原生分页缓存。39 个局部层只回收 2048 token 窗口之前的完整页，13 个全局层保留完整的 BF16 历史。回收在每块注意力完成、草稿拒绝的页回退后执行，位置编号按全局历史继续增长。每路独立管理页链，支持与 DFlash2 合批运行。

`--kvmem 4096` 中的数字在 Muse 上用于检查能否容纳原生窗口，至少要覆盖 `min(2048, max_tokens)`。局部层另外留有边界页和预填充工作空间。此参数不限制全局层。总池由 `--tokens` 控制。启动日志报告两类池的页数和合计字节数。此模式无需主机 KV，也不使用稀疏检索，关闭跨请求前缀复用。完整启动和验证命令见 [Muse Glimmer](muse_glimmer.md)。

## 数字简写

对 Qwen3/3.5，`--kvmem 4096` 给**每个活跃请求、每个使用 KVMem 的注意力层**最多 4096 个显存热 token。四个长请求同时运行时，每层最多缓存 16,384 个热 token。短请求按实际预留长度和页大小分配。热缓存按模型的选页策略更新，不保证只包含最近的 4096 个 token。

手动配置时，单请求逻辑上限取模型配置的上下文窗口（含 `--max_context_length` 的调整），指定 `--tokens` 后还受总池大小限制。数字简写继承显式的 `--chunked_prefill_size`。后端按 KV 精度、层数、并发和实际分片等计算主存 KV 预算，启动日志中显示 `host KV budget`。这个数值只覆盖 KV 数据，进程还需要索引、模型权重和临时空间。若要限制主存 KV 预算，可继续用 JSON 指定 `host_mib`。原有 JSON 默认值不变。

Qwen3/3.5 的数字简写会先留出 sink、最近上下文、prefill 和一个边界页，余下空间最多用于检索 4096 个 token。各模型原有的页对齐、最低容量和推理模式要求仍然有效。

## Qwen4 QSA

Qwen4 全 GPU 专家和混推均可使用原生 QSA 选页，支持 FP16 激活搭配 FP16、FP8 E4M3 或分块缩放 FP4 E2M1 KV。主存保存完整 K/V，GPU 每层保留 `resident_tokens` 个热 token（4 的倍数）。冷页、热槽和 prefill 共用的一层临时 KV 均采用所选精度。

Qwen4 的文本、图片和视频请求默认复用跨请求前缀。相同提示词通常保留最后一个 token 重新计算 logits。图片和视频还需匹配内容和位置。视频按采样后的帧顺序计算内容标识，时间戳随提示词一起匹配。缺少媒体标识时跳过跨请求复用。MTP 同时恢复草稿 KV 和推测状态。TP 要求所有 rank 在同一位置命中。可用 `--prefix_cache false` 关闭。

带视觉编码器的 Qwen4 可在 KVMem 下输入图片和视频，支持普通解码、MTP 和 DFlash2。CUDA 部署默认用 GPU 编码。纯 GPU TP 在权重和维度支持时切分视觉编码器，混推时视觉编码默认使用首卡。

- 默认按需加载视觉权重。`--auto` 计算权重预算，但不提前分配最大工作区。首个媒体请求需要加载权重，大图或视频在显存紧张时可能 OOM。
- `--auto --multimodal` 在启动阶段加载视觉权重，按处理器允许的最大单项图片或视频预留工作区，随后分配 KV。多项媒体依次使用同一工作区。预留会减少 KV 或专家缓存的可用显存，显存不足时自动规划可能改为混推。
- `--multimodal --no_video` 只按单张图片上限预留，并拒绝视频输入。单独使用 `--no_video` 不会预分配工作区。
- `--vision_device cpu` 将视觉编码放在 CPU 上，不占 GPU 视觉权重和工作区预算。语言模型仍遵循原设备配置。

MP4 等视频文件由 `imageio` 调用 FFmpeg 解码，再由模型的视觉编码器处理采样帧。普通图片、GIF 和直接传给原生预处理器的帧数组不会启动 FFmpeg。`--no_video` 只控制运行时行为，不改变安装依赖。

单并发直接复用 KV 和 QSA 索引。切换到无关请求或从较早位置分叉后，被覆盖的后缀不能复用。多并发使用只读主存快照，每个命中的请求单独恢复可写存储。快照额外占用主存，受已有快照预算限制，默认各卡合计 4 GiB。超出预算的检查点会跳过，后续请求使用较短的可用前缀或重新计算。

Qwen4 可直接用 `--auto --kvmem 4096`。规划器固定每请求每层的热缓存额度，自动选择设备、专家放置、并发和 chunk。省略 `--draft` 即可使用无外部草稿的配置。需要自定义 `host_mib` 等 JSON 参数时使用手动配置。

```bash
ftllm server MODEL --auto --kvmem 4096 --draft DRAFT
```

省略 `--max_context_length` 和 `--tokens` 时，规划器先按每请求最多 128K 选择专家放置、并发和 chunk，再根据显存和主存预算扩大单请求窗口，最多到模型原生窗口和 1M 中的较小值。一个请求可以使用共享池的空闲容量。例如 `--max_batch 4` 且 `tokens=1048576` 时，四个请求的输入和预留输出合计最多 1,048,576 token，各请求可以不等长。具体值见启动日志中的 `max_context_length` 和 `tokens`，可用同名参数手动指定。

FP16 和 FP8 KV 下，预留超过 32K 的请求把压缩的 FP32 索引放在映射主存中。每个请求保留独立的索引和页表。长文 prefill 分层暂存索引，独立暂存区最多按 128K 行分配。超过这个长度时，优先借用空闲的注意力工作区暂存当前层的 K 和 V。两者放不下时，分块搬入 QSA 选中的行，同一块内相同位置只搬一次。暂存区不足或不支持分块的形状可以直接读取映射主存。索引精度和 QSA 选择规则保持不变，长请求的速度仍受主存传输带宽影响。FP4 KV 保持原有分配方式。

下面的手动 TP2 配置让四个请求共享 1,048,576 个逻辑 token，每个请求在每层独享最多 4096 个热 token。模型本身须支持相应上下文，实际可运行长度还取决于显存和主存余量。

```bash
ftllm server MODEL --tp 2 --draft DRAFT \
  --max_batch 4 --tokens 1048576 --chunked_prefill_size 1024 \
  --kv_cache_dtype fp8_e4m3 --kvmem 4096
```

长文 prefill 时，FP16 和 FP8 E4M3 KV 可在每张卡上跨层复用暂存区。原生稀疏注意力可借用已有的 FlashInfer 工作区尾部存放 V，选页计划只使用前部。空间不足时会改用独立暂存或直接读取映射的主存，后者可能明显降低速度。FP4 KV 保留原有寻址方式。

设置 `--max_batch` 可让多个请求同时解码。`max_tokens` 是单请求长度上限，`--tokens` 是所有活跃请求的 KV 总预算，省略时取 `max_batch × max_tokens`。调度器按输入长度加最大输出长度（末个输出 token 不占 KV）预留空间；未限制输出时按单请求上限预留。超出总预算的请求会排队，完成或取消后释放额度。每个请求、每层分别使用最多 `resident_tokens` 个 GPU 热 token，`host_mib` 须能覆盖总 KV、页对齐及验证尾部。主机还需为 QSA 索引镜像留出空间：每个全注意力层、每个 TP rank，每 token 另需 `4 × (indexer_head_dim + 1)` 字节，初始容量按每请求 4096 行对齐。

## Inkling-2-Mini

每个活跃请求有独立的 `resident_tokens` 配额，按 KV 页对齐。主模型的 FP16、BF16、FP32、FP8 E4M3 KV 共用同一存储路径。DSpark 草稿按自身的 FP16 精度使用同样的热缓存上限。原版和 GGUF、单 CUDA、纯 GPU 张量并行、单卡 CPU/NUMA 专家混推均使用此布局。

```bash
ftllm server MODEL --auto --max_batch 2 --kv_cache_dtype fp8_e4m3 \
  --kvmem '{"max_tokens":32768,"resident_tokens":2048,"host_mib":8192}'
```

全局层的完整 K/V 按指定 dtype 写入 CUDA 映射的页锁定主存，滑窗层循环复用主存页。主模型的全局 Attention 为每个已提交的完整页建立 mean-K 索引。完整历史页超过显存热缓存后，通用 CUDA 选页后端使用本次首行的归一化 query 对每个 query head 独立评分并归一化，再合并各 head 的分数。它保留开头的 `sink_tokens`、末尾的 `recent_tokens` 和得分最高的 `retrieval_tokens`，分数相同时优先更早的页。选中的完整页按需换入显存，仍然命中的页沿用原槽位。Attention 继续按绝对位置计算距离偏置和温度。稀疏选页可能改变生成结果。

一组分块 prefill 或同一请求的一轮验证共享首行的选页。当前分块、未满页以及待验证尾部按因果顺序直接可见；只有已提交的完整页能进入检索索引。普通 decode 可在页内复用检索，验证由 `retrieval_interval` 控制刷新，新增完整页会刷新。每个请求和 TP rank 独立管理相应的 KV head 与页表。主模型滑窗层和草稿沿用各自的注意力规则，滑窗热缓存至多按窗口长度向上对齐到页。

`max_tokens` 是请求长度上限。`resident_tokens` 是单请求每次全局层访问可以缓存的历史 token 上限。三个选页子预算按页对齐；若合计超出热缓存，先保留前缀，再按最近页和检索页配置的比例分配余量。只设置 `resident_tokens=32768` 时，超限后的三个默认子预算合计 6272 token。以下配置在 1M 逻辑长度下将三项合计设为完整 32K：

```bash
ftllm server MODEL --auto --max_batch 1 --dspark 0 --kv_cache_dtype fp8_e4m3 \
  --max_context_length 1048576 \
  --kvmem '{"max_tokens":1048576,"resident_tokens":32768,"sink_tokens":128,"recent_tokens":2048,"retrieval_tokens":30592,"prefill_tokens":2048,"host_mib":17408}'
```

`host_mib` 为所有并发、层和 TP rank 合计的 KV 主存预算，启动时按配置容量校验。每个请求在首次 prefill 时按输入长度加最大输出长度为全局层预留页锁定主存，并建立 GPU 页表，最大为请求的上下文上限。未指定输出上限时按请求的上下文上限预留。草稿另留验证所需的尾部空间。此后跨页只更新索引和热缓存，请求结束时释放预留空间。

Inkling 的 `sliding_host_tokens` 控制主模型和草稿每个滑窗层在主存中保留的历史 token 数。默认 0，采用模型自身的窗口；更大的值扩大主存环形缓冲区。实现另留未对齐页和推测尾部空间。设置为逻辑上下文上限可保留完整滑窗历史。这项设置不会改变注意力窗口、GPU 热缓存或选页结果。

Mini 的主模型每步有 8 次全局、40 次滑窗访问。FP8 KV、无草稿、上下文长于热缓存时，每请求 2K 热预算占 112 MiB 显存，其中滑窗占 80 MiB。32K 热预算合计占 592 MiB，滑窗仍占 80 MiB。GPU 页表、选页索引、计算工作区和草稿缓存另计。`--auto` 分别报告这些 KV 项目。此模式使用请求私有页，当前用于文本输入，关闭跨请求前缀复用。

## 参考来源

本功能的设计参考了 GitHub 项目 [kvmem/kvmem-llama.cpp](https://github.com/kvmem/kvmem-llama.cpp)，主要借鉴其固定 GPU KV 工作集、主机分层存储，以及基于 query 和 pre-RoPE mean-K 检索历史 KV 的思路。FastLLM 结合自身的分页注意力、请求生命周期和 DFlash/MTP 提交与回滚机制进行了适配。感谢该项目的作者与贡献者。

## 使用

在 `warmup()` 或第一次推理之前配置，配置后不要修改设备、计算/KV 类型或并发数：

```python
model.set_kvmem(
    max_tokens=32768,        # 逻辑上下文上限，不会扩展模型 RoPE 上限
    resident_tokens=8192,   # 每个完整注意力层的 GPU KV 槽位数
    sink_tokens=128,
    recent_tokens=2048,
    retrieval_tokens=4096,
    prefill_tokens=512,
    host_mib=8192,          # 整个请求所有完整注意力层的主机 KV 预算
    retrieval_interval=64,  # 推测验证的检索刷新间隔；1 表示逐轮刷新
)
model.warmup()
```

CLI 对应一个 JSON 配置参数，不需要环境变量：

```bash
ftllm server MODEL --device cuda --max_batch 1 \
  --atype float16 --kv_cache_dtype float16 --speculative_algorithm off \
  --kvmem '{"max_tokens":32768,"resident_tokens":8192,"host_mib":8192}'
```

Qwen3.5 推测解码沿用现有参数，将上述 `--speculative_algorithm off` 替换为：

```bash
# DFlash2
--speculative_algorithm dflash --draft /path/to/DFlash2 --draft_tokens 3
# 内置 MTP 权重
--speculative_algorithm mtp --draft_tokens 3
```

`prefill_tokens` 必须至少容纳 `draft_tokens + 1` 行验证输入。目标 full-attention KV 使用 KVMem；DFlash 草稿保持原有滑窗缓存，MTP 草稿保持原有完整分页缓存。因此 `resident_tokens` 不限制草稿模型的显存；MTP 还需额外分配逻辑上下文上限对应的草稿 KV 和 lookahead 页。

`retrieval_interval` 默认为 64，控制 DFlash/MTP 目标验证的检索评分复用：已提交 token 位置跨过对应间隔时刷新。它是正整数，不要求按物理 KV 页对齐，也不改变常驻或检索页数。需要更短的复用间隔时可设为 32，需要逐轮刷新时设为 1；Python 和 CLI 共用此参数。例如在已有 `--kvmem` JSON 中加入 `"retrieval_interval":32`，或向 `model.set_kvmem` 传入 `retrieval_interval=32`。更长间隔减少检索和换页开销，但查询变化时可能继续使用旧评分并影响输出质量。普通解码仍按 KV 页边界刷新。

除 `max_tokens` 外，token 预算必须按 KV 页长对齐（默认 128）。常驻预算至少覆盖 `sink + recent + retrieval + prefill + 一页`，最后一页用于未对齐边界。主机预算须能容纳逻辑上限下所有完整注意力层的 KV（向上取整到完整页）；内存只在冷页首次换出时实际分配。预算不足、模型不支持或配置组合不支持时会报错。

GPU KV 大小约为 `resident_tokens × 全注意力层数 × KV heads × head_dim × 2 × 元素字节数` 字节，最后两项分别计入 K/V 及其存储精度（FP16/BF16 为 2 字节，FP8 为 1 字节）；此外还有 FP32 mean-K 索引、当前分块的 Q/K 临时张量、GDN 状态和模型工作区。`host_mib` 限制 KV 页备份，不包含模型其他 CPU 内存。`--kv_cache_limit` 与此模式不兼容；显式 `--chunked_prefill_size` 可设置默认 `prefill_tokens`，JSON 中的值优先。

冷页备份使用普通主机内存。CUDA 换页批量提交 K/V 拷贝，每批完成后统一同步，避免逐页显式同步；不增加额外的 pinned 中转副本。所有旧页备份完成后才复用槽位，恢复完成后才发布新页表。

物理驻留与注意力选页分开管理：本轮未选中的完整旧页可以留在空闲槽位中，只有新增页或检索缺页需要空间时，才从未选中的驻留页中按最近使用时间淘汰。缓存命中不会增加注意力可见页，也不改变选页顺序或检索评分；常驻上限和 GPU KV 池大小保持不变。`residentPages` 统计全部物理驻留页，可能大于当前注意力视图的页数。

## 超出原生上下文

KVMem 只改变 KV 存储和注意力选页，扩大 RoPE 范围仍须在模型构造时显式配置。HF 和 GGUF 可使用公共 `--max_context_length`、`--rope_scaling` 参数；GGUF 的默认加载路径不变。Qwen3.5 架构、原生 262144 且符合已知 M-RoPE 配方的模型可用 `yarn` 简写，目标 524288 自动采用 factor=2，目标 1000000 采用 factor=4：

```bash
ftllm server /path/to/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf \
  --device cuda --cuda_embedding --max_batch 1 \
  --atype float16 --kv_cache_dtype float16 --tokens 1000000 \
  --max_context_length 1000000 --rope_scaling yarn \
  --prefix_cache false --cache_history false --speculative_algorithm off \
  --kvmem '{"max_tokens":1000000,"resident_tokens":8192,"sink_tokens":128,"recent_tokens":2048,"retrieval_tokens":4096,"prefill_tokens":512,"host_mib":65536}'
```

该模型的目标 KV 约为每 token 64 KiB，因此 512K / 100 万 token 需要约 32 / 61 GiB 主机 KV 预算，另加权重等 CPU 内存。8192 常驻槽位约占 512 MiB GPU KV，但索引、工作区和草稿缓存另计。支持内置 MTP 共用目标 YaRN 配置（`--speculative_algorithm mtp --draft_tokens 3`），其额外 GPU KV 在这两个长度下约为 2 / 3.8 GiB。

Qwen3.5 目标也可与全部采用滑窗注意力、原生 default RoPE 的 DFlash2 同用：将上述 `off` 替换为 `dflash --draft /path/to/DFlash2 --draft_tokens 7`。草稿保留自身的 RoPE 参数和滑窗，主模型独立使用 YaRN 验证；草稿 Q/K 不与主模型 KV 直接计算注意力，因此两者不要求相同的旋转维度或缩放系数。加载时检查每层布局、窗口及 RoPE 类型，拒绝完整注意力、缩放 RoPE、partial rotary 或 M-RoPE 的草稿。草稿缓存有界，旋转按需计算绝对位置；候选的接受率仍可能随目标 YaRN 和稀疏选页而变化，不能由短上下文加速比推算长上下文速度。

扩展后的容量、位置编码和任务质量需要分别验证。YaRN 和稀疏选页均可能改变输出，成功回答单个长文检索问题不代表通用长文理解质量得到保证。

## 模型接入接口

- `KvMemPages`（`include/kvmem.h`、`src/kvmem.cpp`）只负责逻辑页、槽位、选页、预算和主机备份。批量传输回调与 CUDA/模型解耦，回调须在返回前完成整批传输，包括异常路径。每个请求的每层单独拥有实例。
- `KvMemAppend`（`src/devices/cuda/fastllm-kvmem.cu`）接收归一化的 RoPE 前 Q/K `[1,T,H,D]` 及 RoPE 后 K/V `[H,T,D]`，增量更新 FP32 key-sum 索引，再写入固定 GPU 池。输出 `Data.pageIndex` 是按逻辑顺序排列的借用视图，`Data.dims[1]` 保留完整逻辑长度。
- 模型覆盖 `SupportsKvMem()` 和返回实际 KV 字节数的 `KvMemLayerBytesPerToken(layer)`，如有混合层则覆盖 `KvMemLayerEligible()`，模型特有约束可通过 `ValidateKvMemModel(config)` 校验本次候选配置，在单卡前向入口调用 `PrepareKvMemCaches()`。完整注意力层在 RoPE 之前保留 Q/K，RoPE 之后调用 `KvMemAppend()`，再使用现有 causal paged attention。位置编码仍使用绝对 token 位置。
- 推测验证在每层 `KvMemCache` 上调用 `BeginTransaction(tokens)`，执行一次指定行数的前向，再调用 `FinishTransaction(acceptedTokens, keyCache, valueCache)`。参数是保留的输入前缀行数，包含验证首 token；传 0 表示完全回滚，也可在尚未执行 Append 时取消。禁止嵌套事务、多次 Append 和越界提交。模型还须恢复其他循环状态：Qwen3.5 验证使用独立 GDN 状态，提交相应前缀快照；无可用快照时回滚 KV，再重放已接受输入。
- 调度器释放缓存时调用 `ReleaseKvMemCache()`，不能将借用的 `pageIndex` 返还给全局分页池。禁止隐式 `Data::CopyFrom` 克隆 KVMem 缓存。事务不提供任意历史快照或 prefix 共享；其他模型必须显式接入状态提交与异常清理。

## Qwen3/3.5 的检索与边界

索引保存每个逻辑页、每个 KV head 的 FP32 key sum，查询时除以实际 token 数得到 mean-K。对每个 Q head 计算缩放点积，对所有已提交页做 softmax 后平均各 head 的概率。当前按层独立选页，与 NInfer 的跨层聚合策略不同。

分块 prefill 用首行 query 查询此前已提交的页，避免未来 token 影响之前行的选页；当前 query 所在的全部尾页始终保留，因此压缩页表后的 causal mask 与绝对时间顺序一致。每个 prefill 分块、分块后的首个单 token，以及 decode 的页边界会刷新检索。最后一个 prompt token 独立执行，使用最后的提示 query 刷新检索再采样。

完整冷页首次换出后保持不可变，重复换出复用主机副本。正在写入的半页和整个验证尾部不会被换出；传输完成后才复用槽位和发布新页表。验证只查询此前已提交的索引，新 raw K 暂存至提交时，仅将接受前缀加入 key sum。拒绝尾部的物理页与逻辑长度同步裁剪，后续追加覆盖半页里的无效尾部；拒绝 token 不进入主机备份或索引。

普通解码在已提交的 query 位置跨 KV 页时刷新检索，页内复用评分；推测验证默认每跨 64 个已提交 token 的区间刷新，区间内复用评分，一次验证共享首行 query 的选择。`retrieval_interval=1` 恢复逐轮刷新。刷新间隔以验证前的已提交位置计算，未接受的草稿不推进区间；从普通解码切换到不同的验证间隔或切回时也重新评分。物理驻留缓存与检索刷新间隔分别管理。拒绝尾部不进入索引，整轮取消会使缓存评分失效，避免被取消的首行 query 影响重试。prefill 按分块刷新，分块后的单 token query 也重新评分。这仍是稀疏目标模型的近似策略，不承诺与逐 token 重新检索或完整 KV 的输出逐 token 一致。尚未实现异步预取或目标 graph 捕获。

## 验证入口

`kvmem_pages_test` 覆盖换页、预算、刷新间隔配置校验、因果边界、事务与失败状态；`cuda_kvmem_test` 覆盖 FP16/BF16 激活、同精度及 FP8 E4M3 KV、MHA/GQA、不同 head_dim、检索恢复、大批量换页、稀疏注意力的 CPU 数值参考，以及拒绝/部分接受/全部接受后的 KV 和检索索引一致性、共享缓存释放及模型配置失败的状态保留。检索测试包含默认 64、显式 32 和逐轮刷新，验证区间内复用、跨界刷新、取消重试及普通/推测模式切换。两者都接入 CTest。CUDA 测试需要可用 GPU。
