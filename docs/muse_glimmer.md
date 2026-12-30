# Muse Glimmer 30B 和 1.5 30B 部署

以下 FP8 示例使用 [RedHatAI/Muse-Glimmer-30B-FP8-block](https://huggingface.co/RedHatAI/Muse-Glimmer-30B-FP8-block) 的 Hugging Face 目录。保留两个权重分片、索引、配置、分词器、聊天模板和媒体处理器文件。原模型说明见 [Meta Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B)。

## 1.5 版量化模型

FastLLM 的 `ftllm server` 支持官方 INT4 W4A8、NVFP4 和分块 FP8。三种格式均已在 Linux 双卡 SM120 上验证双图和 MP4 混合输入。保留下载目录的索引、量化元数据、分词器和视觉配置，INT4 目录需保留 `packed_quant_config.json`。下例使用单卡 CUDA。按实际路径替换 `MODEL`，首次验证建议先运行普通解码。

```bash
MODEL=/data/models/Muse-Glimmer-1.5-30B-INT4
ftllm server "$MODEL" --device cuda --atype bfloat16 --kv_cache_dtype bfloat16 \
  --max_batch 4 --max_context_length 8192 --tokens 32768 \
  --chunked_prefill_size 1024 --host 127.0.0.1 --port 8000 --model_name muse
```

将 `MODEL` 指向 1.5 NVFP4 或分块 FP8 目录可用同一命令验证视觉输入。双卡时用 `--tp 2` 替换 `--device cuda`。FastLLM 按请求处理视觉输入，不需要独立版 FastMuse 的 `--media` 参数。用下方接口测试的 `--vision --video` 检查图片和视频是否按消息顺序被识别。

- INT4 文本投影按 256 列分组，加载时整理为矩阵乘所需布局。视觉塔另用 32 列一组的 INT4 或 INT8，按检查点元数据解包。无需先转换整套模型。全局 NoPE 层按 `qat_quantization_spec.json` 对归一化后的 K 和投影后的 V 做每 32 个元素一组的 INT4 量化还原，滑窗层不执行该操作。两者都使用 BF16 缓存，容量按 BF16 计算。
- 对于 compressed-tensors 的 `int-quantized` 检查点，W8A8 支持逐输出通道对称 INT8 权重、BF16 缩放和逐 token 动态对称 INT8 输入。使用 BF16 激活。CPU 回退和 CUDA 共享 `INT8_PERCHANNEL` 行布局，SM75 及以上的多行路径使用 INT8 Tensor Core。目前只用小型合成权重验证，尚未测过完整 W8A8 模型。
- NVFP4 文本权重保留压缩块和张量缩放。SM120 的 BF16 路径把符合条件的投影原地重排成 16 个通道一组，保留每行的缩放系数。预填充按面板临时展开为 BF16，使用 FP32 累加。回到 CPU 时恢复原始字节。草稿层的 KV 行切片保持原布局。使用匹配精度与版本的 assistant 目录启用 DFlash2。例如在上面的命令后增加 `--speculative_algorithm dflash --draft "$MODEL-assistant" --draft_tokens 15 --draft_min_p auto --kvmem 4096`。请根据实际目录名调整 `--draft`。
- 1.5 版模板使用 `reasoning_effort`，可设为 `low`、`medium`、`high` 或 `xhigh`。传入 `none` 或 `off` 时按 `low` 渲染模板。
- GGUF 文本入口复用 FastLLM 的 GGUF 后端，按 Muse 布局整理 Q/K 投影行。GGUF 主模型可以指定配套的 `--draft /path/to/dflash.gguf`。草稿的 QKV 和候选码表各保留一份 BF16 数据，同类型门控和上投影可直接保留量化块。请用匹配的分词器、词表和目标层。小型 Q8_0 测试覆盖预填充、解码、配套草稿加载和双路 CUDA 验证。尚未使用完整 GGUF 主模型验证。
- GGUF 图像输入需指定 `--mmproj /path/to/mmproj.gguf --ori /path/to/original`。原始模型目录需包含匹配的分词器、聊天模板和 `processor_config.json`。投影支持 `muse-glimmer` 和 `muse-glimmer-1.5`，单张图像兼容合并后的时间维权重，视频需要独立的两组 patch 权重。小型 CPU 用例验证了两种布局的视觉前向计算，尚未实测完整视觉 GGUF。
- 核对不同解码路径时固定提示 token、批量和预填充分块。权重精度相同也可能因归约顺序影响临界 token。使用 `test/benchmark/muse_glimmer_concurrent.py` 的 `--logits` 保存每步分数，检查首次分叉前的误差。

## 运行服务

先用当前源码重新构建并安装 FastLLM。Linux NVIDIA CUDA 后端需要编入 FlashInfer 以执行滑动窗口注意力。验证环境使用 SM120、CUDA 13.5 和 Python 3.12。Muse 文本和视觉推理都由 FastLLM 原生执行，无需安装 PyTorch、torchvision 或 TorchCodec。分词和聊天模板通过 `tokenizers`、Jinja2 直接读取本地文件，图像预处理使用 NumPy 和 Pillow。

```bash
ftllm server /data/models/Muse-Glimmer-30B-FP8-block \
  --auto --model_name muse --host 127.0.0.1 --port 8000
```

`--auto` 读取模型配置中的 128 × 128 分块 FP8 量化信息，使用 BF16 激活和 KV 缓存，默认并发 4。双卡条件合适时优先使用 TP2。每层有两个 KV 头，自动分配最多使用两张卡。单会话最长 131072 个 token，自动规划会按显存预算缩短窗口。

| 需求 | 参数 |
| --- | --- |
| 限制单会话上下文和并发 | `--max_context_length 8192 --max_batch 2` |
| 固定双卡 | `--tp cuda:0,1` |
| 降低预填充的临时显存占用 | `--chunked_prefill_size 1024` |
| 指定视觉设备 | `--vision_device cpu` 或 `--vision_device cuda:0` |
| 关闭默认思考 | `--enable_thinking false` |
| 使用 FP8 KV 缓存 | `--kv_cache_dtype fp8_e4m3`，会改变数值，解码走非图路径 |

权重分片合计约 34.4 GB。显存不足时可以在内存充足的机器上显式使用 CPU。纯 CPU 的 Muse 模型用单 token 预热，真实请求的分块大小和 KV 容量预算保持原设置。运行下列命令时按实际物理核心数调整线程数。

```bash
ftllm server /data/models/Muse-Glimmer-30B-FP8-block \
  --device cpu --threads 40 --tokens 8192 --chunked_prefill_size 128 \
  --max_batch 1 --model_name muse --host 127.0.0.1 --port 8000
```

## 对话和媒体

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse","messages":[{"role":"user","content":"2+2 等于多少？只输出数字。"}],"temperature":0,"reasoning_effort":"none","max_tokens":32}'
```

- 支持普通和流式响应。内置聊天模板使用 ATEM，服务端将思考、答案和工具调用分别放进 `reasoning_content`、`content` 和 `tool_calls`。多轮工具调用可直接传回 OpenAI 格式的 JSON 字符串参数。
- 默认开启思考。无工具时，`reasoning_effort: "none"` 会在输入末尾指定直接面向用户回答。有工具时保留接收方选择，模型可能继续产生思考内容。请给思考和工具参数留出足够的生成长度。
- 图片和视频使用 OpenAI 消息中的 `image_url`、`video_url`，同一条消息可以混排多张图片、视频和文本。模型以文本作答，不处理视频音轨。处理 MP4 等视频文件时需将 `ffmpeg` 和 `ffprobe` 加入 PATH。视觉权重随模型载入内存，首次媒体请求时按需转入显存。自动选择视觉设备时，GPU 空闲显存不足会使用 CPU。
- 文本解码由 FastLLM 执行。该权重没有内置 MTP。外部 DFlash2 支持文本推测解码。上下文上限仍为原生长度。

## 并发 DFlash2 与原生窗口 KVMem

文本服务可以选用 [Muse Glimmer DFlash2](https://huggingface.co/z-lab/Muse-Glimmer-30B-DFlash2) 外部草稿，也可以单独启用 KVMem。两项功能都要求单卡 CUDA、BF16 激活和 BF16 KV，建议显式设置批大小、总池和预填充分块。下例同时开启两项功能。

```bash
ftllm server /data/models/Muse-Glimmer-30B-FP8-block \
  --device cuda --atype bfloat16 --kv_cache_dtype bfloat16 \
  --max_batch 16 --tokens 131072 --chunked_prefill_size 1024 \
  --speculative_algorithm dflash --draft /data/models/Muse-Glimmer-30B-DFlash2 \
  --draft_tokens 15 --kvmem 4096 \
  --model_name muse --host 127.0.0.1 --port 8000
```

- 仅使用 DFlash2 时去掉 `--kvmem 4096`。仅使用 KVMem 时去掉 `--speculative_algorithm`、`--draft` 和 `--draft_tokens` 及其参数。启用任一功能后关闭跨请求的前缀复用。
- 草稿与目标模型共享词嵌入和输出头。原始 BF16 草稿保留 BF16，1.5 量化草稿按对应检查点读取。每个请求有独立的草稿状态。调度器合批产生候选并验证，按请求回退未接受的 KV，支持不同生成长度、中途取消和新请求加入。`--draft_tokens` 是候选数上限，范围为 1 到 15，验证时还包含一个锚点。当前批次不超过 8 路时可用满 15 个候选。超过 8 路时，草稿词表投影和目标验证最多使用 7 个候选。每条请求按自己的输出上限截断，未提交的 KV 在本轮结束时回退。
- 加 `--draft_min_p auto` 可在贪心和采样下自动调整草稿数。省略或设为 `0` 保留固定上限策略。自动模式在本轮抽样前根据各请求已验证的前缀选取全批共同长度，采样还参考同并发的实测耗时。接受率很低时，会比较普通解码和推测解码的每个已提交 token 耗时，普通解码期间继续维护草稿 KV。
- 当 `--draft_tokens 15` 时，1 至 8 路可选 15、7、4、2、1 个候选，超过 8 路可选 7、3、2、1 个。调低上限会裁剪并去重这些档位。KV 不足时先尝试更短的档位。每种验证宽度分别缓存 CUDA Graph 并计入显存预算。模型权重仍共享，草稿主干保持检查点的注意力块大小。
- 在 `--device cuda` 下启用 Muse DFlash2 时，命令行默认开启 CUDA Graph。可用 `FASTLLM_CUDA_GRAPH=0` 显式关闭。自动设备规划使用其选定的图设置。
- 开启 CUDA Graph 时，贪心和采样共用草稿图，目标验证和普通解码使用独立的图。目标验证按实际批大小缓存 1 至 4 路、8 路、16 路、32 路和不超过 32 的配置峰值。其他批大小保留常规批量验证并共用固定长度的草稿图。图按需创建，同一进程内应分别记录第一轮和后续各轮耗时。
- 支持批量贪心和采样。采样用目标概率和草稿概率做拒绝采样。需要完整 logits、重复惩罚、严格思考掩码、工具约束或混合贪心与采样的批次走普通目标计算。推测验证的矩阵形状会改变浮点舍入，接近并列的 token 可能与普通贪心不同。高并发下建议分别测量开启与关闭草稿的吞吐。
- KVMem 保留 13 个全局层的全部 KV。39 个局部层按原生 2048 token 窗口回收过期整页。全局 KV 仍受 `--tokens` 总池限制。长请求共享这个池，每条请求的可用上下文取决于同时在用的容量。详见 [KVMem](kvmem.md#回收-muse-glimmer-的局部窗口)。

## 验证

在仓库根目录执行下列命令。第一条无需模型权重。第二条需要已运行的服务，默认检查四路并发、思考模式、工具调用和跨 2048 token 局部窗口的检索。`--vision` 追加两张图片顺序测试，`--video` 通过 FFmpeg 生成短视频并测试图文、视频混合输入。服务已分配完整 131072 上下文时可以再加 `--long`。

```bash
python -m pytest -q test/api/test_muse_glimmer.py test/api/test_auto_config.py
python test/api/muse_glimmer_probe.py --url http://127.0.0.1:8000/v1 --model muse --vision --video
```

### 原生并发与逐位对照

以下脚本一次提交多个独立请求。先比较相同预填充分块与入队间隔下的普通目标和 KVMem。每个 `.f32` 文件保存一路请求每步的完整 FP32 logits。两次运行请使用新的输出目录。前缀命中或分批变化可能改变浮点运算顺序，排查差异时应核对控制台打印的实际预填充长度。

```bash
target=/data/models/Muse-Glimmer-30B-FP8-block
draft=/data/models/Muse-Glimmer-30B-DFlash2
bench=test/benchmark/muse_glimmer_concurrent.py
common="--batch 4 --tokens 65536 --steps 24 --stagger-ms 8 --cases text ragged window long short"
python "$bench" "$target" $common --logits full --output full.jsonl
python "$bench" "$target" $common --kvmem 4096 --logits ring --output ring.jsonl --reference full.jsonl
diff -qr full ring

python "$bench" "$target" --batch 16 --tokens 131072 --steps 32 \
  --draft "$draft" --draft-tokens 7 --kvmem 4096 --output concurrent.jsonl
```

最后一条覆盖异长请求、窗口边界、采样和取消后补位。日志中的 `peak_batch` 表示该请求实际参与的最大联合验证批次。`accepted / proposed` 统计已通过目标校验的候选比例。脚本中的文本提示循环使用四条样例，接受率只适用于这些输入。

给并发脚本加 `--adaptive` 可测试与服务端 `--draft_min_p auto` 相同的策略。下面的 `high_temp` 用温度 2、top-k 128、top-p 1 压低接受率，便于观察切档。日志中的 `min_k` 和 `max_k` 是该请求实际参与的验证宽度范围，均不含锚点。`plain` 统计自动策略选择普通解码的轮数。采样输出有随机性，比较性能时应同时记录实际接受率。

```bash
python "$bench" "$target" --batch 4 --steps 192 --repeat 2 --cases high_temp \
  --draft "$draft" --draft-tokens 15 --kvmem 4096 --adaptive --output adaptive.jsonl
```

比较单路和 16 路时，可在同一模型进程里重复每组请求。下面用首轮观察首次开销，再取后续三轮的中位数。`e2e_tps` 从提交首个请求开始计时。等长且未取消的批次还会输出 `decode_tps`，以整批收到首个 token 后的时间估算持续解码吞吐。异步返回时，该值可能包含部分提前生成的 token。用 `--no-graph` 可复测关闭 CUDA Graph 的路径。`tail` 用不同的输出上限检查某些请求仅剩一个 token 时的处理。

```bash
for batch in 1 16; do
  python "$bench" "$target" --batch "$batch" --tokens 131072 --steps 128 \
    --draft "$draft" --draft-tokens 15 --kvmem 4096 --stagger-ms 4 \
    --cases text short prose tail --repeat 4 --output "muse-${batch}.jsonl"
done
```

### CUDA 性能复测

`test/benchmark/muse_glimmer.py` 直接调用 FastLLM 的批量生成接口，支持单卡和双卡 TP，使用 CUDA Graph、BF16 激活和 BF16 KV 缓存。输入是固定种子生成的 token ID，适合逐个比较两次运行的输出 ID。每个并发档先预热，首 token 延迟从首个请求提交前计到整批收到首个 token，持续解码吞吐从第 4 个 token 之后计到最后一个 token。结果文件包含各轮耗时和完整输出序列。请为不同构建使用不同的文件名。

```bash
CUDA_VISIBLE_DEVICES=0 python test/benchmark/muse_glimmer.py /data/models/Muse-Glimmer-30B-FP8-block \
  --batches 1 2 4 8 16 --length 1024 --steps 128 --repeat 3 --output before.jsonl

# 切换到待验证的 FastLLM 构建后执行
CUDA_VISIBLE_DEVICES=0 python test/benchmark/muse_glimmer.py /data/models/Muse-Glimmer-30B-FP8-block \
  --batches 1 2 4 8 16 --length 1024 --steps 128 --repeat 3 --output after.jsonl --reference before.jsonl
```

对比 1.5 NVFP4 的单卡和双卡时，先指定同一模型路径，再用 `--tp` 选择可见卡中的前一张或前两张。脚本按检查点保留 NVFP4，`--dtype bfloat16` 用于未指定量化的张量。并发脚本也支持 `--tp 2`，DFlash2 和 KVMem 仍限单卡。

```bash
export CUDA_VISIBLE_DEVICES=0,1
for tp in 1 2; do
  python test/benchmark/muse_glimmer.py "$MODEL" --tp "$tp" --dtype bfloat16 \
    --batches 1 4 --length 256 --steps 24 --repeat 3 --output "nvfp4-tp$tp.jsonl"
  python test/benchmark/muse_glimmer_concurrent.py "$MODEL" --tp "$tp" --dtype bfloat16 \
    --batch 2 --steps 16 --cases text ragged window long \
    --logits "scores-tp$tp" --output "mixed-tp$tp.jsonl"
done
```

多请求模式下，空闲队列最多等待 1 毫秒以合并到达的提示，最后一次请求数变化后等待 200 微秒。进行中的解码不等待。测量独立请求的延迟时，可设置 `FASTLLM_IDLE_PREFILL_BATCH_WAIT_US=0` 关闭等待。

`--reference` 按并发数、输入长度、输出长度和随机种子匹配基线，计时结束后逐步检查各请求的输出 token。缺少匹配记录或出现差异会以非零状态退出。此项检查适用于相同配置下的回归测试。随机输入的 token 一致性无法衡量任务准确率。

`e2e_tps` 为整批输出 token 总数除以从首个请求提交到最后一个 token 返回的秒数，包含预填充。`times` 记录整批收到每一步 token 时的累计用时，单位为秒。按相同的步数比较两次运行的累计用时，可以观察不同输出长度下预填充和解码对总延迟的影响。

Linux 下可用 Nsight Systems 单独采集每个并发档的 kernel。运行以下命令前将 CUDA 的 `libcudart.so` 所在路径加入动态库搜索路径。采集覆盖一次预填充和之后的解码，分析稳定解码时跳过第一个解码步。多路请求可能分批进入预填充，按实际批次划分时间区间。

```bash
CUDA_VISIBLE_DEVICES=0 nsys profile --sample=none --cpuctxsw=none --trace=cuda \
  --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop \
  --export=sqlite -o muse4 python test/benchmark/muse_glimmer.py /data/models/Muse-Glimmer-30B-FP8-block \
  --profile --batches 4 --output muse4.jsonl
```
