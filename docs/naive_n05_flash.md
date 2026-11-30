# Naive-N0.5-Flash-FP8 混合推理

## MiMo-V2 DSA checkpoint

`model_type=mimo_v2`、`enable_dsa=true` 的 split-QKV checkpoint 复用
`NaiveN05FlashModel`。原始 `config.json` 和 safetensors 无需改名或转换。
模型工厂同时识别 `MiMoV2ForCausalLM` / `MiMoV2DSAForCausalLM` 架构名；
运行时仍使用 `naive_n05_flash` 分派 TP、KV 缓存、思考与工具解析。
非 DSA、融合 QKV、全局 attention sink 或带共享专家的 MiMo 配置会明确报错。

已对照的 MiMo checkpoint 为 48 层、hidden size 4096，含 9 个 DSA 全局层和
39 个滑窗层；Q/K 为 192 维、V 为 128 维，前 64 维使用 RoPE。全局/SWA
分别有 4/8 个 KV heads，滑窗为 128。首层为 dense MLP，其余 47 层每层有
256 个专家、每 token 选 8 个；索引器为 16 heads × 128 维、top-k 2048。
这些结构和权重名称与 Naive 的现有实现一致，FP8 专家权重可直接复用加载路径。
`attention_value_scale=0.707`、不同的全局/SWA RoPE theta 和滑窗 sink
均从原始配置或权重读取。配置未给出的索引器尺寸使用上述默认值，并已核对权重形状。

8 张 H20（SM90）部署示例：

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
bash install.sh -DUSE_CUDA=ON -DCUDA_ARCH=90
FASTLLM_CUDA_GRAPH=1 ftllm server /path/to/MiMo-V2-DSA \
  --model_name mimo-fastllm --tp 8 --dtype auto --atype bfloat16 \
  --cuda_embedding --max_batch 32 --tokens 1048576 --threads 16 \
  --cache_history false --enable_thinking false --port 8000
```

### 启动时预分配 KV

普通 BF16/FP8/FP4 KV 的多卡 TP 路径在预热结束时为每张卡建立固定容量的 KV 池，
不依赖 Hopper、EP8 或 CUDA Graph，也不需要额外环境变量。`--tokens` 控制全局层
的总 token 预算；`--max_batch` 控制请求槽位数量，`--chunked_prefill_size` 控制
各卡共享的滑窗 prefill 工作区。自动容量以 `--gpu_mem_ratio` 指定的整卡显存比例
为上限，扣除已用显存、滑窗、前缀快照及页表等开销，再按负担最重的卡计算。
未指定 `--max_batch` 时按 512 路预留，不会因显存不足自动下调。
显式 `--tokens` 超出预算会在启动时报错。

全局层使用分页 KV；滑窗层保留固定长度
的请求窗口。GPU 前缀缓存共享全局页引用，并在预算内保存滑窗快照，不使用 CPU
KV 历史缓存。页表和滑窗按分配大小使用独立的池，避免请求结束、恢复及冷启动的
分配顺序不同造成碎片。运行期间不为这些 KV 调用 `cudaMalloc`。
纯显存与 KVMem 的共享页池均按实际物理页准入，并预留请求剩余输出所需的页；
多个请求共享的前缀只计一次。因此活跃请求的逻辑长度之和可以超过物理 token 池，
互不共享的输入仍受实际容量限制。余量不足时排队，前缀命中本身不会绕过输出预算。
`--indexer_tp_storage context_shard` 可同时用于纯显存 KV 和 KVMem：每个 TP rank
只保存各逻辑页中的一段 Indexer K，独立存储复用主 K 的页号、前缀引用和写时复制。
BF16/FP8 纯显存路径中的默认 `replicated` 与 `layer_shard` 将本卡的 Indexer K 和主 K 存在同一页中；
FP4 主 K 使用独立的 FP8 Indexer 页，三种布局均共享主 K 的物理页号和生命周期。
分片计算要求 CUDA SM80+、16×128 的 FP8-query Indexer，页长须能被 TP 数整除；
支持普通解码、DSpark 验证及 CUDA Graph，未开启 Graph 时复用相同的分页计算路径。
各 TP rank 在计算和通信前完成申请；池耗尽时返回容量错误，清理受影响请求，
后续请求仍可处理。解码跨页只更新页表内容，满足复用条件时保留 Graph 和设备表。
CUDA Graph、采样和临时算子工作区有各自的分配策略，不属于这项 KV 保证。
CPU、按层串行、其他 KV 类型、草稿模型及跳过预热的直接调用保留原路径。

### H20 上的 FP8 DSA decode

在 QK=192、V=128、缓存按 16 字节对齐的 Exp18 中，每个 rank 的行数乘以本地 Q 头数达到 128 时，
稠密、TopK 2048 和混批 decode 均可使用融合内核。对 attention TP1、TP2、TP4、TP8，
分别从 2、4、8、16 行起生效。CUDA Graph 按捕获的行数选择内核，回放时读取各行当前的长度和页表。
混批中的稠密行读取连续位置，稀疏行读取自己的 TopK 列表。更小的批次沿用按 key 分块的内核。

### Indexer prefill 计算精度

在启动或预热前通过 `--indexer_compute_dtype` 选择打分方式。Python API 使用同名参数。
`--indexer_dtype` 单独控制 Q/K 量化和 K 缓存存储。

| 取值 | 长前缀 prefill 的选位方式 |
|---|---|
| `auto`（默认） | 沿用模型原有计算路径。 |
| `fp8` | 原生 FP8 打分，保留 3072～4096 个候选，再按 BF16 重算候选分数，选出 2048 个位置。 |
| `fp8_direct` | 直接按原生 FP8 分数选出 2048 个位置。省去 BF16 精排，可能改变入选位置和模型输出。 |

两种 FP8 模式共用仓库内的 Hopper CUDA 内核、因果掩码和同分时优先较小位置的规则。
它们需要 FP8 Q/K 和支持的 prefill 形状。非 Hopper、key 数不超过 4096、解码和 Graph 捕获等情况沿用原路径。

### DSA FP4 KV（实验性）

Naive/MiMo 的 CUDA TP 路径可显式设置 `--kv_cache_dtype fp4`，不要求启用 KVMem，
仅将 DSA 主 attention 的 K/V 改成 E2M1 FP4，每 16 个值配一个 E4M3 scale。
SWA 窗口和前缀快照继续使用 FP8 E4M3，Indexer 继续沿用 FP8 缓存及原来的
`--indexer_dtype` 选择；该选项不启用或关闭 FP8 Indexer 评分，也不改变模型权重。
该组合要求 `--tp` 总设备数至少为 2、BF16 计算和启动预热。每个 Attention DP 组可以只有一张卡。
使用 GPU 分页池时，Attention DP 支持普通解码和 DSpark。DSpark 的草稿 KV 使用 BF16。
普通 TP 和 KVMem 的 FP4 路径仅支持关闭草稿的配置。

在已有 CUDA TP 的启动命令或 deploy worker 参数中，将
`--kv_cache_dtype fp8` 改为 `--kv_cache_dtype fp4` 即可。普通显存模式使用 GPU 分页池；
需要主机 KV 备份时再显式配置 `--kvmem`。其余容量、NUMA、
TP/EP、Indexer、请求并发和攒批参数仍由启动配置指定，没有预设模型路径或机器地址。
普通 TP 的 FP8 Indexer 支持 `replicated`、`layer_shard` 和 `context_shard`。
Attention DP 支持 `replicated` 和 `context_shard`，与 PD 一起部署时使用 `replicated`。
既有 `--kvmem` 主机内存预算会根据 FP4 的实际存储字节重新检查；固定 `--tokens`
时不会自动扩大上下文容量。

每行布局为 `[width/2 个 packed value 字节][width/16 个 scale 字节]`。
这是 Naive 的逐行布局，不可直接套用其他模型的 FP4 整页 planar 布局。
GPU 分页池、KVMem 主机分页池和 GPU 热缓存使用相同布局，换入/换出按完整行复制，不重新量化。
DSA K/V 的净存储降为 FP8 的 9/16，减少 43.75%；页表、Indexer、SWA、
前缀快照和工作区开销需另计。

KVMem prefill 将已有 FP4 历史解码到预分配、各层复用的 BF16 工作区；
普通显存 prefill 通过分页视图读取 FP4，匹配的算子使用 BF16 staging。decode 直接读取
GPU 分页池或热缓存中的 FP4。CUDA Graph 沿用设备指针表与动态页表，不固化请求地址。
Hopper 上，每个 rank 至少 32 行、QK=192/V=128 时，FP4 decode 支持 64Q/4KV、32Q/2KV、16Q/1KV 和 8Q/1KV。
四种形状均支持最多 2048 个位置的稠密注意力、TopK=2048 和稠密/TopK 混批。
每组 8 或 16 个 Q 头共享一个 KV 头。内核按头将数据及其 scale 预取到共享内存，用 BF16 Tensor Core 计算 QK/PV，沿用全局 softmax。
缓存仍保存 FP4，并非使用原生 FP4 Tensor Core 指令；MMA 累加顺序可能与标量路径
产生合理的数值差异，不要求逐位一致。紧凑参数表保留
Graph 重绑和动态页表；资源不足时回退到 8-head 共享或原有标量路径。
其他形状保留原路径；不使用要求 BF16/FP8 原始布局的 TMA 路径。
FP4 解包使用向量读取，prefill 的 BF16 工作区可复用 Hopper 分块注意力，
减少重复解包与全局 FP32 score 工作区。
FP4 block 的 payload 写入和 KVMem 行搬运按实际地址对齐选择向量宽度，
非对齐视图保留较窄或逐字节回退。Hopper 的匹配 decode 形状还复用单请求内
的 RoPE 角度，融合 DSA KV 量化及 Indexer 写入；量化和 BF16 舍入规则保持不变。

回归目标为 `naive_n05_fp4_kv_test` / CTest `naive_n05_fp4_kv`，覆盖独立
CPU 量化参考、K/V 跨页读写、共享前缀尾页复制、KVMem 热缓存换出与重载、
2～512 token 的分页 prefill 与显式解量化参考逐位对照、
稠密/稀疏 DSA 和 CUDA Graph 回放时切换缓存地址、页表及有效 batch；
RoPE 写入还覆盖 packed QKV、带 scale 的 FP8 Indexer、79～449 路边界和 Graph
重绑；TP4 回归覆盖两种 Indexer 分片的扩页、请求生命周期与前缀恢复。
普通显存回归还对照 KVMem FP4 检查 eager/Graph logits，覆盖 replicated、
layer_shard、context_shard 三种 Indexer 存储、跨页增长和跨请求前缀恢复。
PD 交接支持 replicated/layer_shard：传输 FP4 K/V、FP8 SWA 和独立
Indexer，不重新量化；TP 的 BF16/FP8/FP4 均使用 v3 状态格式。
PD 也支持 P 使用纯 GPU KV、D 使用 KVMem，详见 [PD 部署](fastkv_pd.md)。PD 的 context_shard 限制保持不变。
在启用 `-DUNIT_TEST=ON` 的 CUDA 构建中，GPU 空闲后可运行：

```bash
cmake --build build --target naive_n05_fp4_kv_test naive_n05_fp4_vector_test -j2
cmake --build build --target naive_n05_verify_graph_test -j2
ctest --test-dir build -R '^naive_n05_(fp4_(kv|vector)|kvmem(_transition|_prefix)?_fp4_.*|gpu_fp4_.*|pd_.*)$' --output-on-failure
```

这是实验路径；上述回归检查存储和执行一致性，不代表 FP4 与原模型精度等价。
使用目标模型前仍需检查长上下文 logits、任务准确率和端到端速度。

### Indexer 按层分卡存储

多卡 CUDA TP 可加 `--indexer_tp_storage layer_shard`，将 DSA 层按顺序轮流
分配给各 TP rank。每层的 Indexer 权重和历史 K 只保存在所属 GPU，由该 GPU
计算 Indexer，并将整数 TopK 广播给所有 rank；主 attention 的 TP 布局保持原样。
默认值 `replicated` 保留每卡复制。此参数目前仅支持 Naive/MiMo DSA 模型，
需要至少两张 TP 卡，并在加载后预热前设置；可与 `--indexer_dtype fp8` 独立组合。

分卡不改变 Indexer 的精度配置。分页缓存和自动容量计算使用各卡实际宽度，
总 token 容量以负担最重的卡为准。9 个 DSA 层在 TP8 下，一张卡持有 2 层，
其余各持有 1 层。自动预算会将省下的空间用于更多上下文；固定 `--tokens`
时则直接降低显存占用。代价是增加 TopK 广播，并停用原先依赖 K 副本的
Indexer context parallel，长上下文 prefill/decode 可能变慢，需按负载选择。
批量 decode 每层只广播一次整批 TopK，支持现有的预捕获 Graph 回放。

### H20 上的 TP8/EP1 MXFP4 解码

Naive Exp18 使用 BF16 激活、TP8/EP1 和 `--max_batch` 1 到 4 时，后端会检查八个
SM90 设备、专家分片、量化比例和内核驻留条件。检查通过后，启动日志会显示
`backend=mega-tp/packed-stage`。DSpark 7 显式设置 `FASTLLM_NAIVE_MOE_FUSION=1`
时可使用最多 8 个请求。长 prefill 需要逐层恢复专家权重，因此 5 到 8 个请求默认沿用原有 TP 后端。

解码和验证直接读取常驻的重排专家权重，再通过 TP all-reduce 合并各卡结果。
加载时逐层释放原始专家分片。长 prefill 在每卡共享的单层缓冲区还原权重，再执行常规 TP 专家计算。

### SM90 上的 DSpark 验证分派

这里的验证行数是一个 Attention rank 在本轮处理的 token 总数。DSpark 7 每个请求占 1 到 8 行。
例如三个请求分别占 8、3、7 行时，本地 Attention 处理 18 行。CUDA Graph 可以把请求补齐到捕获桶，
重放时仍从设备读取实际位置、长度和 KV 绑定。PDL 只改变相邻 kernel 的启动依赖。

| 后端入口 | 行数和布局如何影响执行 |
|---|---|
| DP SWA | 支持本地 1–128 行、每个请求 1–8 行的 BF16 或 E4M3 ring KV。1–16 行逐查询计算，更大批次在同一请求内共享最多四个查询的 KV。每个请求使用自己的起始行，尾部查询和空位置分别处理。 |
| DP DSA | BF16 的一个或两个 KV 所有者可用 协作内核，两请求长度可不同。更多所有者及 FP8 KV 走分段融合，支持 1–128 行、Top‑K 2048、缓存容量 2049–65536。容量指图预留空间，重放时 live 长度可低于 2048。不符合分段融合容量条件时，由已有短上下文或通用 DSA 接手。 |
| DSA Indexer | 打包权重保留 Q、K、权重投影的原有顺序。1–2 行使用小 GEMV，3–64 行使用打包 GEMM，65–128 行按设备和行数检查三个参考 GEMM 的 split‑K 方案。无法共用归约方式时向同一缓冲区写三个连续分区，后续准备核直接读取。BF16 每组最多两个查询，FP8 最多四个，分组以请求边界为限。 |
| MXFP8 QKV 和 O 投影 | 小批量按 8、16 行 tile 分派，大批量按 32、64、128 行 tile 分派。尾 tile 只发布有效输出。投影依赖权重布局、对齐和可用工作区，单行保留现有投影入口。 |
| TP8 Attention、Router 和 TP 收尾 | TP 的 SWA 与 DSA 使用本地 head 分片。BF16 ring SWA 在 1–8 行可走四阶段路径，余下形状按布局和 peer 工作区分派。Router 在可用时由 Attention 收尾写出。TP 本地专家到 AllReduce/Add/RMSNorm 的 PDL 在 2–16 行内按实际前驱判断。复制的 DSA 小核要求同一份 KV，上下文分片 DSA 另外检查页布局和容量。 |
| 首个稠密 MLP | 9–128 行可用 16 行 TMA tile 合并 gate、up 和 SwiGLU，最后一块掩掉多余行。down 投影独立。小行数和更大矩阵沿用对应的稠密计算后端。 |
| MXFP4 专家 | EP8 的 decode arena 容纳每 rank 1–128 个公共行，按上界 8、16、32、64、128 选择模板。单源行可用更小的 prologue。各 rank 按公共行数选同一集体操作，实际短 rank 和空 rank 屏蔽无效路由。TP8/EP1 已选 MegaMoE 时，内置路由按最多 32 行分块，外部已选路由按最多 8 行分块。 |
| 草稿 Attention、MLP 和 head | DP 单个本地 KV 所有者的 Attention 支持 1–8 行，多个所有者由已有批处理入口接手。DP 稠密 MLP 在 1–16 行内合并投影、激活、残差及归一化，超过 16 行用批量 GEMM。owner head 可处理 1–8 个本地请求，受词表、采样配置和 cooperative grid 驻留容量约束。此处 head 的计数单位是请求。 |

### EP8 与内置 MegaMoE

MiMo FP8 在 8 张 H20 上可直接使用 `--tp 8 --ep 8`：Attention 保持 TP8，
MoE 每卡放置 32 个完整专家，默认调用内置 MegaMoE W8A8，无需额外的
MegaMoE 开关或 `.so` 路径。`--ep 1` 使用原来的 MoE TP 路径；省略 `--ep`
时默认也是该路径（显式环境配置除外）。启动 JSON 支持 `"ep": 8`。

```bash
FASTLLM_CUDA_GRAPH=1 ftllm server /path/to/MiMo-V2-DSA \
  --tp 8 --ep 8 --dtype fp8_e4m3 --atype bfloat16 \
  --cuda_embedding --max_batch 4 --threads 16 --cache_history false
```

SM90 构建默认将 kernel 编入 FastLLM 主库。源码改编自 DeepGEMM，固定版本的
头文件、MIT 许可证和原始文件哈希位于 `third_party/deep_gemm_ep8`；构建和
推理均不需要安装 DeepGEMM Python 包或加载独立适配器。明确请求 `--ep 8`
但卡数、硬件或构建不支持时会报错。EP 必须在加载模型前选定。

内核沿用已有的权重布局，支持 1～4 路解码 CUDA Graph。大于 64 行的 prefill
在 TP/EP 边界按 token 均衡分成 8 份，每张卡每轮最多提交 64 个不同 token。
各分片长度至多相差 1；空分片以 0 行参与同一轮专家计算和同步。各卡完成自己的
输出分片后，通过 NVLink peer copy 直接汇集到原输出张量。主机同步保证拷贝前
分片已完成、所有读取完成前源张量不会复用；无需填充输出或增加 GPU 缓冲区。
此优化只接入上述 H20 EP8 后端，不会自动用于其他模型、GPU 架构或 EP 卡数。
32 个本地专家共享按路由总数和对齐余量计算的 6080 行中间池，所有层复用
43.92 MiB/卡持久工作区，比原 8 行版本增加
29.82 MiB/卡，不增加专家权重副本。工作区硬上限为 48 MiB。
合批 Graph 沿用每个请求独立的 KV 缓存；请求数量、顺序、缓存地址/容量或
Attention 区间改变时重新校验并捕获，不为每个 batch size 保留一套 Graph。
至多 64 行的输入仍由每张卡提交一份 hidden state，避免给短 decode/verify 添加
额外汇集通信；router 投影也保持复制执行。超过 4 路及 verify 保留 eager。
W8A8 与原 W8A16 并非数值等价，可能改变 logits。详细限制和独立校验命令见
[`USAGE.txt`](../tools/mega_moe_sm90/USAGE.txt)。

激活和 KV cache 使用 BF16，专家保留 checkpoint 的 FP8。CUDA 13.0 的
低比特 prefill 编译单元单独使用 C++17，规避 NVCC 与 libstdc++ 13 在
`std::destroy_at` 上的 C++20 内部编译错误，其余 CUDA 单元保持原有标准。
加载器还修复了并行合并专家权重时对 `unordered_map` 的无锁插入/删除：
读取数据保持并行，权重发布、合并、注册与删除共用互斥锁，避免偶发丢失
`gateup_proj.weight`。`hf_parallel_merge` 回归会连续加载并核对所有合并内容。

回归覆盖 MiMo 模型识别、配置拒绝、CLI 的 BF16/TP 默认值、注意力和 8 卡
计算；完整模型验证覆盖算术、排序、代码生成及 4377/9957-token 的长文检索。
生成的质数函数另通过 2023 个输入用例；OpenAI 兼容 API 的 8 路并发对话、
工具调用及工具结果续写、流式输出等 12 项检查通过。
这些测试未覆盖 checkpoint 配置中的完整 1M 上下文。

### MiMo 在 8×H20-3e 上的实测

在上述 TP8 / FP8 专家 / BF16 激活与 KV 配置下，完整 checkpoint 加载约
145 秒。原生接口使用 2048 个随机输入 token、256 个固定输出 token，关闭
历史缓存，结果如下。总吞吐包含 prefill；解码速度为请求级中位数。

| 同时提交请求数 | 总输出吞吐（token/s） | 解码速度（token/s/请求） | 首 token 中位数（秒） |
| --- | --- | --- | --- |
| 1（两次） | 70.5–81.0 | 103.0–109.3 | 0.68–1.30 |
| 8 | 107.1 | 18.19 | 4.27 |
| 32 | 110.6 | 4.79 | 16.76 |

`max_batch=200` 的同类测试在生成完成前发生 `cudaErrorMemoryAllocation`，
当时 device 0 仍报告约 90 GiB 空闲；尚未确认根因，不能将它解释为显存容量
耗尽，也不能报告为完成的 200 并发结果。部署示例因此使用 `max_batch=32`。
原生测速为保证长度使用 `min_length=256`，会走全词表采样路径。

另一次 HTTP 排队测试使用 `max_batch=32`，同时提交 200 个不同的数字串
聊天请求，每请求实际输入 3097 token、固定输出 32 token，200/200 成功。
整轮耗时 368.17 秒，总输出 6400 token（17.38 token/s，包含输入处理与排队），
请求延迟中位数 242.42 秒。8 卡整轮平均 GPU 忙碌率 69.49%、SM 活跃度
37.42%、Tensor Core 活跃度 1.43%、显存带宽活跃度 1.72%；每卡平均
42.87 GiB 显存、201.79 W。它验证的是限流后的 200 路 HTTP 服务，不代表
200 个请求同时在 GPU 解码；这些硬件活动指标也不等于模型 FLOPS 利用率。

### MiMo FP8 BS1 CUDA Graph

`FASTLLM_CUDA_GRAPH=1` 现在允许 GPU 常驻的 FP8 E4M3 专家进入单行 TP
解码图路径，保留 FP16 专家激活、BF16 attention/KV 的现有算术。专家指针表
在预热阶段初始化；若 MoE 退回需要 CPU 读取路由的实现，则禁用该缓存的图捕获。
FP8 多行合批和 speculative verification 仍使用原有 eager 路径。

8×H20 的完整 MiMo 对照覆盖 127、254、2047、2048、2049-token 输入，
共 128 个输出位置，每个位置比较全部 152576 维 FP32 logits。Graph 与 eager
逐字节一致，最大绝对误差及 RMSE 均为 0；另有 6 次 256-token 测速请求的
输出 token 序列一致。

Linux CTest `naive_n05_tp_graph`、`naive_n05_tp_fp8_graph` 覆盖长度边界、
请求缓存复用、采样模式切换、capture begin / instantiate 失败回退。
两个测试固定 `FASTLLM_CUDA_CUSTOM_ALLREDUCE=1`，使跨进程比较采用相同的
通信归约顺序；未固定时自动调优可能选择不同后端，连 prefill logits 也会出现
小幅差异。正常服务继续保留原有自动调优设置。

Nsight 在每张卡上确认每 token 一次 `cudaGraphLaunch`。GPU 0 的每步
kernel 数从此前的 947 减至 849（946 是普通 kernel 发射 API 次数），专家 gate/up+SwiGLU 与 down+reduce 仍为
约 1.258 / 1.453 ms/token，与原 eager 的 1.263 / 1.458 ms 接近。
原始波形、logits、测速脚本及结果保存在 `/root/fastllm/run/cuda_graph/`；
本地结果目录为 `mimo_results/cuda_graph/`。

同一进程内切换 Graph 开关，保持输入、权重、精度和通信后端一致，预热后
按 eager / graph / graph / eager / eager / graph 顺序各测 3 次。
完全不加载 Nsight，2048 输入、强制 256 输出，排除首 token 的结果如下：

| 路径 | 三次解码 token/s | 中位数 token/s | 中位数 ms/token |
| --- | --- | ---: | ---: |
| eager | 108.07 / 112.96 / 111.90 | 111.90 | 8.937 |
| CUDA Graph | 133.38 / 140.61 / 135.74 | 135.74 | 7.367 |

本组完整解码段吞吐提升 21.3%；排除前 16 个输出 token 后，Graph 稳定段
中位数为 140.61 token/s。

另一次已注入 Nsight、尚未开启采集的进程测得 eager / graph 中位数为
97.38 / 74.48 token/s，且通信自动调优结果也发生变化；不能把这组数据当作
无 profiler 的吞吐。正式性能结论采用 `cuda_graph/plain/results.json`；
逐 kernel 采集数据用于确认图回放和归因，不用其墙钟时间推算生产速度。

## 编译与启动

```bash
bash install.sh
FT_NUMAS=1 numactl -C 0-31 -m 0 \
  ftllm server ~/hfmodels/Naive-N0.5-Flash-FP8 \
  --device cuda --moe_device numa
```

`-C` 指定 CPU 编号；小写 `-c` 指定 NUMA 节点，不能用 `-c 0-31`。
默认线程数会考虑 `FT_NUMAS` 和进程 CPU affinity，并给推理控制线程预留 CPU。
在 32 个可用逻辑 CPU 的配置中自动选择 28 个 NUMA 工作线程，也可以显式指定 `--threads 28`。
不要让忙等工作线程占满 `-C` 指定的全部 CPU；工作线程占满可用 CPU 时可能造成调度争抢。
保持 `--dtype auto`，保留 checkpoint 的 FP8 专家权重。激活和 KV cache 默认使用 BF16。
完整的 `model-00001-of-00049.safetensors` 等分片可以直接加载，无需手动补索引文件。
长 prefill 默认自动分配 CPU/GPU 专家；如需关闭 GPU 专家 prefill，在启动前设置
`FT_GPU_PREFILL=0`。此开关在进程初始化时读取。


长请求可按显存容量设置 `--chunked_prefill_size 8192`；默认分块为 2048。
`--device cudapp=2` 将主干按层分到两卡，长 prefill 的专家可同时由 CPU 和两张 GPU 执行。
实际线程数、分块和并行度需按硬件调整，测量结果见[Benchmark](benchmarks/naive_n05.md)。

## 实现范围

- CUDA 执行稠密层、路由、注意力及输出投影；专家权重保存在 NUMA。decode 专家由 CPU 执行，长 prefill 按路由负载分给 CPU 与各辅助 GPU 并行执行。
- 支持 Q/K 192 维、V 128 维、前 64 维的部分 GPT-NeoX RoPE，以及不同全局/滑窗 RoPE 参数。
- 滑窗注意力保留 127 个历史 token，计入 attention sink 和 value scaling。
- 全局层支持 FP8 indexer、因果约束及稳定的 top-2048 选择；索引键保存在对应请求的 KV cache 中。
- NUMA 专家使用动态 W8A8：每 128 个激活使用独立 FP32 缩放系数，在 GEMM 中应用激活和权重的缩放，并对齐原始实现的 BF16 舍入顺序。参考 FP8 内核使用的 FP32 → FP16 向零截断 → FP8 舍入也在 NUMA 路径中保留。
- 默认以 2048 token 分块 prefill，可用 `--chunked_prefill_size` 覆盖；每次 Forward 处理一条序列。跨请求前缀复用使用模型专用的 CPU KV 归档，HTTP 请求由现有调度器处理。

稀疏索引和稳定 Top-K 按形状选择 CUDA 或 CPU 路径。已记录的完整模型验证最长输入为 32727 token；模型配置中的 1M 上下文尚无完整验收结果。

## 工具调用与跨请求前缀缓存

默认启动自动根据 Naive 的 XML 模板选择 `qwen3_coder` 工具解析器，支持 `tools`、
工具结果消息和流式增量；`tool_choice=required` 或指定函数时复用 XML 工具选择引导。
也可以通过已有的 `--tool_call_parser` 显式覆盖解析器。
Python 接口也会把工具历史中的 JSON 参数字符串转换为模板所需的对象。
请求通过 `chat_template_kwargs.enable_thinking=true` 开启思考时，思考内容放入
`reasoning_content`，工具调用仍放入 `tool_calls`；默认启动不开启思考。

MoE 启动默认启用 `--cache_history true`；可用 `--cache_history false` 关闭。
完成或中止请求时，仅记录已经执行 Forward 的 token，排除尚未计算 KV 的最后一个输出。
后续请求按 token ID 匹配最长公共前缀，支持相同请求、追加工具结果、较短请求和分支请求。
相同请求仍保留一个输入 token 重新计算 logits。

归档在 CPU 分块保存滑窗裁剪前的 K/V，以及全局层打包的索引键；命中时全局层恢复完整
前缀，滑窗层只恢复边界前所需的 127 个 token，并恢复绝对位置和调度状态。
不可变归档块可在分支请求之间共享，当前请求的 KV 独立分配。
恢复过程只操作 CPU 内存，不等待其他请求的 GPU Forward。

归档最多保留 5 条已完成记录，按最近使用顺序淘汰。已完成、活动和待恢复请求共享
主机内存预算，共享块只计一次，最后一个引用释放时归还额度。
预算按 serving token pool（未设置时使用模型最大上下文）和每 token 归档大小估算，
目标至少为 8 GiB，再受可用主机/容器内存四分之一的限制；无法读取内存信息时以
40 GiB 为上限。预算在首次记录时确定，仅按实际保存的 token 分配，无新增环境变量。
长会话可以使用其他记录释放的额度；预算不足时淘汰已完成记录，仍不足则保留已缓存
前缀，其余输入正常计算。活动请求持有的块不会因淘汰而失效。
该模型的归档始终使用 CPU 内存，不受 `--cache_fast` 影响，不额外常驻 GPU KV 副本。
API 的 `usage.prompt_tokens_details.cached_tokens` 表示本次命中的输入 token 数。

### 本地 Codex CLI

`/v1/models` 的 Naive 模型目录提供 `none`（关闭思考）和 `low`（开启思考），默认 `none`。
Naive 的 `low` 是思考开关，没有较短的思考 token 预算；Codex 自动生成会话标题时也会
继承此设置。交互速度优先时保留 `none`。首次长提示仍需完整 prefill，后续请求通过
历史缓存复用前缀。

Codex 的自动标题请求有 30 秒超时，长 prefill 时排队生成可能超时并在下一轮重试。
以下命令通过 `X-FastLLM-Codex-Title-Mode: local` 显式启用本地标题：服务端仅匹配
Codex 的标题提示和对应 JSON schema，从用户请求提取不超过 36 字的标题，直接返回，
不进入模型队列。标题是请求文本的摘要标签；普通对话、工具调用和其他结构化输出仍由
模型生成。不带此请求头时保留模型生成标题的行为。

获取当前服务的模型目录并启动客户端：

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8080/v1/models -o /tmp/naive-n05-models.json &&
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
codex --no-daemon -m naive-n05 \
  -c model_provider=fastllm \
  -c model_catalog_json=/tmp/naive-n05-models.json \
  -c model_reasoning_effort=none \
  -c cli_auth_credentials_store=ephemeral \
  -c features.plugins=false -c features.remote_plugin=false -c features.apps=false \
  -c web_search=disabled -c check_for_update_on_startup=false \
  -c analytics.enabled=false \
  -c model_providers.fastllm.name=FastLLM \
  -c model_providers.fastllm.base_url=http://127.0.0.1:8080/v1 \
  -c model_providers.fastllm.wire_api=responses \
  -c model_providers.fastllm.requires_openai_auth=false \
  -c 'model_providers.fastllm.http_headers={"X-FastLLM-Codex-Title-Mode"="local"}' \
  -c model_providers.fastllm.supports_websockets=false \
  -c model_providers.fastllm.request_max_retries=0 \
  -c model_providers.fastllm.stream_max_retries=0
```

仅关闭 `remote_plugin` 不会关闭插件目录的其他远程查询；此命令关闭整个插件功能。
`cli_auth_credentials_store=ephemeral` 让这个本地客户端不读取持久化 ChatGPT 登录凭据，
避免发送前等待远程用户设置查询超时；不会删除已有登录、技能或会话记录。
`NO_PROXY` 与 `no_proxy` 保证本地 API 直连。代码或配置更新后应重启服务和 Codex，
并重新获取模型目录；旧进程与旧目录文件不会自动加载修改。


`tools/naive_n05_flash_bench.py` 默认关闭历史缓存；加 `--cache_history true` 可测前缀复用，并通过 `cached_input_tokens` 查看命中。
缓存只减少命中前缀的 prefill。恢复边界可能改变计算批量和浮点累加顺序，不保证任意边界的 logits 逐位相同。

## DSpark 推测解码

支持配套的 `Naive-N0.5-Flash-FP8-Draft` checkpoint，沿用现有命令行参数：

```bash
FT_NUMAS=1 numactl -C 0-31 -m 0 \
  ftllm server ~/hfmodels/Naive-N0.5-Flash-FP8 \
  --device cuda --moe_device numa --threads 28 \
  --draft ~/hfmodels/Naive-N0.5-Flash-FP8-Draft --draft_tokens 7
```

Draft 使用 5 层 BF16 Qwen3 骨干、1024-token 滑窗、学习的 mask embedding 和
vanilla Markov head。目标模型的 8 个中间层输出经投影成为 draft 上下文；目标模型的
embedding 和输出头共享。DSpark 从 anchor 所在的第 0 个位置开始预测，7 个位置均可
作为候选，与仅使用后续 mask 位置的 DFlash 不同。
默认置信度阈值为 0.5，可用已有的 `--speculative_dspark_confidence_threshold` 调整。

随机采样采用[标准拒绝采样](https://arxiv.org/abs/2211.17192)：候选来自完整归一化的
draft 分布 `q`，以 `min(1, p(token)/q(token))` 接受；拒绝时从归一化的
`max(p-q, 0)` 采样，全部接受则额外从目标模型分布采样一个 token。
目标和 draft 均应用温度、top-k、top-p、重复惩罚及最低生成长度限制。
贪心分布是此算法的退化情形。拒绝后的 KV 和中间特征按实际接受长度回退。

验证阶段的线性层使用与逐 token decode 相同的归约顺序，避免 BF16 舍入改变路由并
逐层放大。历史缓存同时归档 draft 的投影特征，命中后只恢复最后 1023 个位置；
请求提前结束时不把未输出的候选发布到前缀缓存。
需要工具名称/参数约束或工具正文采样的请求，以及要求返回 logits 的请求，使用逐 token
目标推理；这些请求仍可使用 draft 上下文归档和前缀缓存。

NUMA FP8 W8A8 内核按行数选择小块及打包路径，小块共享最多 8 行的权重解码，
同时复用多列的激活读取；较大块复用 8 行 × 32 列的 BF16 点积。
不均匀专家组使用现有分组任务队列并优先处理较大的组。优化覆盖不同 token 行数和尾块，
不依赖固定的候选数量。

### 复现与验证

开启 `UNIT_TEST` 后编译以下目标。配对基准在同一个进程内加载同一组目标和 draft 权重，
每题分别完整生成普通和推测回答预热，再交替测量两条路径，关闭历史缓存，记录各 token
时间、候选接受率和完整输出。生成后的代码在独立子进程执行测试。
生成结果写到仓库外的报告目录，再交给代码检查工具复验。

```bash
cmake -S . -B build-fastllm -DUNIT_TEST=ON
cmake --build build-fastllm -j16 --target naive_n05_speculative_bench \
  numas_fp8_moe_bench speculative_sampling_test naive_n05_draft_test
python3 tools/naive_n05_speculative_check.py \
  --model ~/hfmodels/Naive-N0.5-Flash-FP8 --write-cases /tmp/naive-cases.json
FT_NUMAS=1 FT_THREADS=28 numactl -C 0-31 -m 0 \
  build-fastllm/naive_n05_speculative_bench \
  ~/hfmodels/Naive-N0.5-Flash-FP8 ~/hfmodels/Naive-N0.5-Flash-FP8-Draft \
  /tmp/naive-cases.json /tmp/naive-results.json
python3 tools/naive_n05_speculative_check.py \
  --model ~/hfmodels/Naive-N0.5-Flash-FP8 \
  --report /tmp/naive-results.json --output /tmp/naive-code-checks

# 不均匀路由：7 行、64 个专家、每行选 8 个，其中 4 个为公共专家。
FT_NUMAS=1 FT_THREADS=28 FT_GPU_PREFILL=0 numactl -C 0-31 -m 0 \
  build-fastllm/numas_fp8_moe_bench 7 40 64 4

# 使用原 checkpoint 自带的 Torch 实现导出 draft 骨干参考。
python3 tools/naive_n05_draft_fixture.py \
  --draft ~/hfmodels/Naive-N0.5-Flash-FP8-Draft --output /tmp/naive-draft-fixture
build-fastllm/naive_n05_draft_test /tmp/naive-draft-fixture
ctest --test-dir build-fastllm --output-on-failure \
  -R '^(speculative_sampling|naive_n05_history|naive_n05_attention|numas_fp8_eager_moe(_avx2|_hybrid)?)$'
```

## Logits 对照

工具 `tools/naive_n05_flash_logits.py` 导出未经采样处理的 logits，按相同 token 前缀比较。
`reference` 使用 checkpoint 自带的 Transformers 模型代码和原始 FP8 eager experts；专家逐层搬到 GPU，适合显存不足以容纳整个模型的机器。
参考环境验证使用 Transformers 5.17、PyTorch 2.10.0+cu128、kernels 0.16.0 和 accelerate。

先用模型 tokenizer 生成一份输入 token ID JSON，例如 `[151644, ...]`，两个后端使用同一文件：

```bash
FT_NUMAS=1 numactl -C 0-31 -m 0 \
  python3 tools/naive_n05_flash_logits.py fastllm \
  ~/hfmodels/Naive-N0.5-Flash-FP8 --device cuda --moe_device numa \
  --input-ids input.json --output fastllm.npz --steps 3

python3 tools/naive_n05_flash_logits.py reference \
  --model ~/hfmodels/Naive-N0.5-Flash-FP8 --device cuda:0 \
  --input-ids input.json --output reference.npz --steps 3 \
  --teacher-forcing fastllm.npz

python3 tools/naive_n05_flash_logits.py compare reference.npz fastllm.npz
```

两个采集命令均可增加 `--repeat-to 2057`，验证跨过 2048 个索引候选后的稀疏注意力。
比较输出包括 MAE、RMSE、最大绝对误差、余弦相似度、概率分布 KL、top-1 和 top-10 重合数。
如果生成 token 已分叉，必须使用 `--teacher-forcing` 对齐后续输入，工具会拒绝比较不同前缀的 logits。

## 回归测试

开启 CMake `UNIT_TEST` 后：

```bash
cmake -S . -B build-fastllm -DUNIT_TEST=ON
cmake --build build-fastllm --target naive_n05_attention_test naive_n05_history_test numas_fp8_eager_moe_test -j16
ctest --test-dir build-fastllm -R 'naive_n05_(attention|history)|numas_fp8_eager_moe' --output-on-failure
```

CUDA 测试覆盖部分 RoPE、GQA、滑窗边界、attention sink、稀疏因果掩码、FP8/BF16 indexer 与分数相同时的稳定选择。
NUMA 测试以独立标量参考覆盖 W8A8 量化、FP8 次正规数、BF16 舍入、专家分组和请求规模变化，同时运行 AVX512 与 AVX2 路径。

新增的 `naive_n05_history_test` 验证真实请求初始化和缓存钩子，覆盖精确重复、短请求、
任意公共前缀、127/128 滑窗边界、跨块恢复、分支互不影响、多模态隔离、关闭清空、
命中与重复记录时的 LRU 更新，以及 CPU 恢复不等待 Forward 锁。
工具解析回归可运行 `python3 -m unittest discover -s test/toolcall -p 'test_qwen*.py'`。
Naive 思考与工具混合输出回归：
`python3 -m unittest discover -s test/api -p 'test_naive_n05_tools.py'`。


## 仅量化 MoE 专家的 NVFP4 导出

`tools/naive_n05_export_nvfp4.py` 将原始 FP8 专家反量化后，导出为 E2M1 权重、
每 16 列一个 E4M3 缩放值和每矩阵一个 FP32 缩放值。采用就近舍入，平局取偶数；
该导出未做激活校准或量化感知训练。推理使用 BF16 激活。
注意力、路由、首层稠密 MLP、词嵌入及输出头原样复制。

导出需要有 CUDA 的 PyTorch 和 safetensors，输出目录必须不存在：

```bash
python tools/naive_n05_export_nvfp4.py \
  --model ~/hfmodels/Naive-N0.5-Flash-FP8 \
  --output ~/hfmodels/Naive-N0.5-Flash-MoE-NVFP4

FT_NUMAS=2 numactl -C 0-63 -m 0,1 \
  ftllm server ~/hfmodels/Naive-N0.5-Flash-MoE-NVFP4 \
  --device cuda --moe_device numa --threads 40
```

运行时自动识别 safetensors 中的 NVFP4 格式，使用与 Qwen4 相同的紧凑 E4M3 NUMA
布局；无需设置新的环境变量。`nvfp4_export.json` 记录量化方法、采样权重误差和全部
非专家张量的 SHA256。已验证的导出含 36,096 个专家矩阵；472 个非专家张量的字节校验
全部通过。权重分片从 293.465 GiB 缩至 170.025 GiB，减少 42.1%。

导出器的小规模回归无需加载完整模型，覆盖舍入、全零专家、分块缩放和非专家
字节一致性。使用已安装 PyTorch 和 safetensors 的 Python 运行：

```bash
python -m unittest discover -s test -p test_naive_n05_export_nvfp4.py -v
```

### 八卡 CUDA 专家推理

CUDA 专家使用现有的紧凑 `NVFP4_BLOCK_16_E4M3_PACKED` 行布局：每行保存
4 字节原始 FP32 全局缩放，每 16 个权重保存 8 字节 FP4 数据和 1 字节原始 E4M3
分块缩放，行末对齐到 4 字节。保留一份 GPU 专家权重，模型文件无需重新导出。
CPU/NUMA 专家继续使用原始紧凑布局。

Gate 和 Up 各行保留自己的全局缩放，避免归一化到同一最小值造成溢出。
CUDA MoE 支持默认 BF16 和 FP16 激活，沿用原生 FP32 分块缩放路径的点积顺序、
归约、SwiGLU 和路由舍入。内核按需解码 FP8 并乘行全局缩放，不缓存展开的 FP32
分块缩放。测试用两种布局的同一权重检查输出逐 bit 一致。
8 张 32 GiB RTX 5090 可以使用普通设备映射把 48 层分配到八卡：

```bash
ftllm server ~/hfmodels/Naive-N0.5-Flash-MoE-NVFP4 \
  --device '["cuda:0","cuda:1","cuda:2","cuda:3","cuda:4","cuda:5","cuda:6","cuda:7"]' \
  --moe_device '["cuda:0","cuda:1","cuda:2","cuda:3","cuda:4","cuda:5","cuda:6","cuda:7"]' \
  --max_batch 1 --mtp 0 --tokens 8192 --chunked_prefill_size 512 \
  --cuda_slab 288 --cache_history false
```

这是按层分配，不是张量并行。对该 checkpoint 的 3028 亿个专家参数，紧凑专家数据
连同行全局缩放约占 158.992 GiB；相比每块保存 FP32 缩放的 12 字节布局，
减少约 52.508 GiB。
实际进程显存还包含稠密权重、KV cache、工作区和分配器开销。

`cuda_nvfp4_compact_moe_test` 用独立 FP64 参考检查原始 FP4/FP8 解码、不同 Gate/Up
全局缩放、零与最大分块缩放，以及 BF16/FP16 的多种路由批次，并与 FP32 分块
缩放布局逐 bit 对比。开启 `UNIT_TEST`
后可编译并运行：

```bash
cmake --build build-fastllm --target cuda_nvfp4_compact_moe_test -j16
ctest --test-dir build-fastllm --output-on-failure -R '^cuda_nvfp4_compact_moe$'
```


## 多卡专家辅助

长 prefill 复用 `GetNumasMoeCudaAssistDevices()`，识别 TP、`cudapp` 和 `FT_MOE_ASSIST_DEVICES` 的设备列表。
调度器根据 CPU 和各 GPU 的预计完成时间分配专家；各 GPU 使用独立 worker、stream、cuBLAS handle 和工作区锁。
保留 FP8 激活量化、BF16 舍入、独立 route 写回及按专家 ID 的归约顺序；GPU worker 失败时先等待全部任务结束，再执行完整 CPU 回退。
此路径的 decode 专家仍在 CPU，辅助卡主要用于长 prefill。

## KV 容量与数值边界

全局层按 `input_token_length + output_token_limit - 1` 预留 KV，受模型和请求上限约束，并按 128 token 对齐。
SWA 只预留窗口和当前 chunk 所需空间。预留是物理容量提示，不改变逻辑长度；无输出上限或缺少输入长度元数据时保留增量扩容。
RoPE 与 AttentionValues 按实际维度计算；Indexer 要求量化块宽为 128，不支持的布局、类型和设备明确报错。
Grouped Marlin 的工作区同时覆盖按专家分组和按 route 填充的布局，不依赖固定专家数。

## TP 候选输出与小批 MoE

普通 TP 解码和 DSpark verify 会自动在每卡选择局部候选，在 CPU 合并全局候选，
减少完整词表的回传。Greedy 保留原 CUDA Top1 的并列分数顺序；有限 Top-k 采样按
分数降序、token ID 升序。普通采样在选择前缩放温度，DSpark 使用原始分数选择，
随后沿用原概率构造、接受/拒绝采样及 KV 提交规则。

紧凑采样支持 K=2..64、每卡词表不超过 262144、全局词表不超过 2^24；这些是算子
工作区和 FP32 token ID 格式的边界，不依赖 RTX 5090、TP8 或固定模型词表。
Greedy 不受上述每卡词表大小限制。要求完整 logits、重复惩罚、最短输出长度、
词表约束或超出紧凑算子边界时，保留原完整 logits 路径。普通串行推理沿用原实现。
Graph 复用同时校验候选模式、K、温度缩放以及已有的缓存地址/容量和通信 generation。

BF16/NVFP4 小批 MoE 对 2..8 行、top-k<=16 按专家稳定分组，保留原 route ID 和
每个 token 的加权累加顺序。每个输出 tile 在一个 CTA 内完成 K 归约，避免后续行
的路由选择改变已有前缀结果。与逐行计算比较使用既有数值容差；相同路径的 eager、
Graph replay 和后缀路由变化下的前缀比较仍要求逐 bit 一致。其他数据类型和尺寸
继续走已有调度，跨设备 scratch 迁移也保留。

这些路径没有额外环境开关。`FASTLLM_TP`、`FASTLLM_DSPARK_TOKENS` 和
`FASTLLM_DSPARK_CONFIDENCE_THRESHOLD` 是现有 CLI 的有效配置接口，继续保留。

启用 `UNIT_TEST` 和 `USE_CUDA` 后，相关 CTest 为 `naive_n05_logits`、
`naive_n05_verify_selection_{2,4,8}`、`naive_n05_verify_selection_graph`（Linux）、
`naive_n05_tp_graph`（Linux）、`cuda_nvfp4_marlin_grouped_rows` 和
`cuda_nvfp4_marlin_cross_device_rows`。`speculative_sampling` 还覆盖 CPU 概率与残差采样。


## 草稿投影融合与独立 TP / DP

草稿 Q/K/V 与 Gate/Up 在模型加载阶段分别合并，沿用 WeightMergeRule 的所有权规则，
合并成功后删除原条目。上下文 K/V 从合并 QKV 建立只读行视图，不另存合并权重缓存。
BF16 草稿支持 Q/K RMSNorm、RoPE 和 KV 写入融合；SwiGLU 保留先将 SiLU 舍入为
BF16 再相乘的数值语义。布局不满足融合条件时保留原算子路径，Graph 和 eager 均可运行。

草稿默认跟随主模型的 CUDA TP 设备数；未配置主模型 TP 或草稿布局不支持时，
在切分权重前回退单卡。可用 `--dspark_tp_size N`（别名 `--dspark-tp-size`）
显式指定草稿卡数，`1` 固定单卡。CLI 优先于兼容的旧环境配置 `FASTLLM_DSPARK_TP`：

| 值 | 执行方式 |
|---|---|
| 不设置 | 自动跟随主模型 CUDA TP，不支持时回退单卡 |
| `1` | 单卡草稿 |
| `2`、`4` 等整数 N | QKV/Attention/O 与 MLP 均按 N 卡切分 |
| `mlp:2`、`mlp:4` 等 `mlp:N` | 每卡计算完整 Attention 并持有完整 KV，只有 MLP 切分 |

配置在草稿第一次使用多卡时固定，不支持加载后切换。Target 已配置 TP 时，草稿采用其
设备列表的前 N 张卡；否则从草稿当前设备开始，按可见 CUDA 设备编号补齐。不会把
target/head 的并行度改成 N。Markov proposal 仍在草稿首卡运行，采样概率直接写入
各请求的候选链存储，避免一次全词表中间复制；保留相同的概率与 RNG 语义。
大批量、无需 top-k/top-p 过滤的 proposal 将 BF16 偏置相加与温度 softmax 融合，
保留 BF16 舍入及归约顺序；小批次和过滤采样沿用原实现。
支持的 BF16 上下文 FC 按草稿设备复制，大批量已接受特征按行分给各卡投影和归一化，
TP 模式再汇集结果供 KV 提交使用，小批次保持首卡路径；DP 模式在请求所属卡上
直接完成 FC、归一化与 KV 投影，减少中间汇集和重复传输。权重副本与工作区纳入启动预热。
仅 MLP TP 会产生计算所需的 Attention 副本；分片与副本都释放父投影的原始存储，
不额外保留未分片大矩阵。

并行实现按实际设备数量处理，不限定为双卡或四卡。N 不能超过可用设备数或 target TP
设备数，MLP 中间维度必须能被 N 整除；完整 TP 要求 Q 头数可分，KV 头数不足时
在相邻 query 分片间复制完整 KV head。当前路径要求 CUDA embedding、BF16 稠密投影、peer access，
不支持 low-memory 模式；head_dim 为 4 的倍数且不超过 256，草稿 block 在 2..31 范围。
显式指定不支持的布局时明确报错；自动模式仅在切分前回退，启动日志报告实际并行度。

各层 K/V 投影使用权重行视图和 batched GEMM；工作区只保留激活与小指针表，
不复制未分片的 K/V 权重。草稿拥有独立通信组、持久工作线程和 Executor，不替换 target 的通信组。
所有从卡提交完成后首卡才允许复用输入存储。Graph 捕获失败时统一释放各卡 graph 并回退
到相同 TP 策略的 eager 路径。未为上下文更新新增 CUDA Graph。

Linux CUDA CTest 中，`naive_n05_draft_fusion` 与 `naive_n05_draft_kv` 覆盖融合数值、
布局拒绝、请求复用及跨窗口更新；`naive_n05_draft_tp_*`、`naive_n05_draft_mlp_tp_*`
覆盖完整/仅 MLP TP、MQA、2/4/8 卡、Graph/eager、捕获失败回退和非零首卡。
TP 改变 GEMM 与跨卡归约顺序，跨策略使用既有数值容差；同一策略 Graph/eager 要求逐位一致。

草稿并行度仍需按实际硬件和请求测量，不承诺线性加速。

高并发也可显式使用 `--dspark_dp_size N`（别名 `--dspark-dp-size`），与
`--dspark_tp_size` 互斥；旧环境入口对应 `FASTLLM_DSPARK_TP=dp:N`。
每张卡保存完整 BF16 草稿骨干，按完整请求分摊计算，减少草稿层间归约；因此权重占用
高于 TP。每个请求具有固定的草稿设备，KV 只保存在该设备，请求重排、取消补位和
缓存存储复用都保留设备归属。DP 不要求 Q/KV 头数或 MLP 宽度能被副本数整除。
结果按原请求顺序汇集，模型训练的 `block_size` 不变。
Graph 捕获失败使用相同的 DP eager 路径；不指定 DP 时继续使用默认 TP/单卡选择。
当前 proposal 与接受/拒绝采样仍在首卡，DP 参数只改变草稿骨干及对应 KV 的分工。
在纯 Attention DP 的 GPU 分页部署中，草稿可以随请求的 attention 组放置。
`naive_n05_draft_dp_*` 和 `naive_n05_draft_dp_storage_*` 覆盖 2/4/8 卡、
Graph/eager、固定 KV 归属、非首卡存活请求与空闲存储复用。

纯 GPU 的 [PD 分离](fastkv_pd.md) 支持草稿 TP 和上述按组放置。P/D 使用相同的草稿模型和兼容的 KV 布局。
Attention DP 的主 DSA KV 可使用 FP4，FastKV 同时交接独立 FP8 Indexer 和已提交的 BF16 草稿窗口。
D 端恢复候选空间并使用本地图。KVMem 的 PD 接收适配器目前仍要求关闭草稿。

纯 Attention DP 与兼容的 MegaMoE 布局在验证 Graph 中复用本地 hidden、residual、
router 和专家分发，避免每层汇集全局 hidden。草稿所需的中间层特征及最终输出仍按
原行序收集；不支持的模型布局或 eager 验证保留原路径，候选长度和并发数没有特定值限制。
Hopper 的 FP8 DSA 预取路径支持多个 KV group；满足 GQA/对齐条件时每组共享 KV 加载，
其余架构与形状保持通用实现。


## 普通 TP 解码合批

未配置 DSpark 草稿模型时，Naive TP 支持服务端按 `--max_batch` 合并活跃请求。
例如保留现有 TP8 启动参数，设置 `--max_batch 2 --mtp 0`，并移除
`--speculative_algorithm`、`--draft` 等草稿参数。`--mtp 0` 本身不会关闭显式启用的 DSpark。

多个请求共享一次 TP worker 派发，QKV、输出投影、路由、稠密 MLP 与词表投影按多行执行；
Attention/Indexer 使用各请求独立的 KV、位置及长度。为保持普通解码的专家归约顺序，
MoE 专家投影暂按请求执行，其余投影和层间通信仍按多行执行。权重沿用原有分片，不复制 KV
或增加合并权重缓存。采样配置、最短输出限制与历史 token 仍按请求分别处理。
当前服务调度器仍逐请求 prefill，再对活跃请求合批 decode；指针式 ForwardBatch
也接受按请求顺序打包、无 padding 的变长输入。

合批 Graph 状态与单请求 decode、DSpark verify 分开。满足已有 Graph 后端约束时，
最多八个单 token 请求复用每卡一个 Graph；请求顺序、数量、KV 地址/容量、
Attention 区间或候选选择配置改变时重新检查。更大 batch、prefill 和 Graph 捕获失败
使用同一合批前向的 eager 路径。没有新增环境变量，融合和 Graph 仍遵循现有设置。

本路径仅为普通 CUDA TP 开启合批能力。草稿解码和非 TP 模式仍使用现有单请求路径；
它不是两个独立 GPU stream 同时跑两份模型。多行投影共享权重读取，具体吞吐收益
取决于各请求的专家重合度、上下文长度与硬件，需要端到端测量。

### TP 跨请求历史前缀复用

Naive CUDA TP 支持 `--cache_history true`，普通解码、普通合批和 DSpark 共用已有的
CPU 历史归档。按完整 token 前缀匹配，可复用重复、追加、缩短和中途分叉的请求。
SWA 归档保留已移出活动窗口的历史行，DSA 包含 index key，DSpark 同时保存已提交
hidden features；未接受的草稿以及结束/取消后未发出的后缀不会作为命中前缀发布。

归档只保存一份逻辑 KV；TP 恢复时重新分片，并向共享 KV 头的 rank 复制对应头。
请求创建仅恢复私有 CPU 状态，首次前向由各 rank 并行上传 CUDA，避免与其他请求的前向工作区竞争。
单个存活请求可复用上一请求的空闲 GPU 分配，恢复内容后再执行；有其他存活请求时不转移 KV 所有权。
Graph replay 完成后记录新行，每卡批量暂存后统一下载，不将 CPU 下载放入 Graph 捕获，保留已有融合路径。
需要单 token target 前向并收集草稿 hidden states 时，也可使用单行 Graph；
恢复完草稿上下文后直接开始推测的请求继续走原有 Verify Graph。
缓存使用上述共享主机预算，最多保留 5 条已完成记录，不新增配置环境变量。
`--prefix_cache` 的通用 paged-cache 开关不代替这个模型的 `--cache_history`。

历史归档及恢复包含 CPU/GPU 传输，有固定开销；命中 token 数不等于端到端收益。
短前缀可能不比重新 prefill 更快，应按实际上下文和命中率测量首 token 延迟及生成速度。

## SWA 验证的 Tensor Core PV

以下分别说明独立算子及整层融合。模型优先尝试满足准入条件的整层路径，
再按 QKV/core/O 分段回退；分段算子的行数调度不代表整层路径的选择。

SM103 的 BF16 环形 SWA 验证在已有准入范围内，按 query/head 工作量选择输出 tile
和线程数，并用 BF16 MMA 计算 PV。QK、256-lane softmax 归约树和 BF16 概率舍入
保持原实现；PV 的 FP32 累加顺序不同，因此不保证与标量路径逐位一致。
当前覆盖 Q/K=192、V=128、窗口128、每个 KV 头对应8个 query 头，及每卡
8/16/32个 query 头。每行仍独立解析请求缓存、候选 offset 和运行期长度，
空行不访问 KV；不假定 batch 等于8或只有一个请求。

大 batch 保留先前的 bulk/query-reuse 调度。其他 SM、FP8 KV、非环形缓存和未满足
准入条件的布局保留原回退；MMA 指令另有编译期 SM80 下限保护。普通单行调用默认
继续用原 PV。没有新增环境变量、依赖库、权重副本或全局 scratch，也没有改变
启动期捕图和运行期 Graph 复用的约定。

`naive_n05_swa_verify` 覆盖因果窗口、候选提交/拒绝、动态缓存换绑、空行、多个请求
及 KV 头布局。MMA 与标量参考按 BF16 误差界比较，缓存、回退和同一路径 Graph
replay 仍要求逐位一致。单算子误差界不等于整模 logits 误差界；更换累加顺序时
需分别报告真实激活上的算子误差及完整模型偏移，不能只用 top-1 一致作为精度结论。

## SWA 验证的多行 QKV/RoPE

SM103、每卡 Q 8 头/KV 1 头、BF16 输入/权重/缓存、Q/K=192、V=128、
hidden=4096、rotary=64、环形窗口128的验证路径，2～16个候选行使用行间共享权重的
MMA QKV/RoPE。一个 CTA 同时处理最多8行及16个投影通道，把旋转配对的两列安排在
同一个 CTA 内，直接写 query 和私有候选 KV 槽，省去独立投影归约和 RoPE 节点。
8行使用片上共享内存预取权重，以改善多层权重超过 L2 的访问；2～7和9～16行
保留直接读取。预取资源不足时先退到直接读取，再按原有准入回退。
各行仍携带自己的请求缓存、候选 offset 和运行期有效长度；支持不同请求、非满8行、
Graph 指针换绑和失活行。权重保持原行主序，不增加权重副本或全局 scratch。

分段 QKV/RoPE 的普通单行解码及单行验证保留原实现。更大行数、其他 SM、FP8 KV、分页/非环形布局、
bias、别名或资源不满足要求时回退；已支持的1～7行精确 GEMV 仍作为资源回退。
主机只在 SM103 准入，设备指令有 SM80 编译期保护，另检查实际 kernel image 的
PTX 版本与动态共享内存配置。沿用 `FASTLLM_NAIVE_SWA_QKV_FUSION`，不新增开关、
依赖库或运行期捕图流程。DSA 前端的行数准入不随 SWA 扩大。

MMA 改变投影 FP32 累加顺序，保留投影、RoPE 乘积和 V 缩放的 BF16 舍入边界，
不承诺整模逐位一致。`naive_n05_qkv_test` 对可精确表示的输入要求完整 query/cache
逐位一致，并用随机输入分别检查每行 Q/K/V 的相对 L2，避免未写缓存稀释误差。
还覆盖候选共享、窗口边界、失活行、Graph 重放及拒绝时无写入。

## SWA 验证的分段 QKV 与 attention 融合

上述 SM103 BF16 准入下，2～7 个候选行可以在同一 cooperative kernel 内完成
QKV/RoPE/私有候选 KV 写入和 attention。每行保留独立的请求缓存、候选 offset、
运行期有效长度和指针换绑；不要求来自同一个请求。候选 KV 全部写完后通过本卡
cooperative grid 同步再读取；QKV 和 attention 顺序复用动态共享内存，不新增
持久 scratch、权重副本或跨卡通信状态。

启动前检查实际 kernel image/PTX、共享内存和整个 grid 的同时驻留能力；首次能力
检查不在捕图中执行。输出须已经分配，输入/输出/缓存别名及布局在写入前检查。
资源、形状、架构不满足时返回原 QKV/RoPE 和 attention 路径。8 行继续采用已有
共享内存预取 QKV 和独立 attention，其独立实测更快；更大行数不进入本项融合。
沿用 `FASTLLM_NAIVE_SWA_QKV_FUSION` 与 `FASTLLM_NAIVE_SWA_CORE`，任一关闭均回退。
不新增依赖、环境变量或请求期间捕图逻辑。

融合 QKV 使用 32 个 warp 分摊 K 维，分段路径使用 16 个，FP32 累加顺序不同；
BF16 投影、RoPE 和 V 缩放边界不变。测试分别检查逐行 Q/K/V/attention 相对 L2，
未写缓存保持逐位一致，并覆盖失活行、多请求、窗口边界、Graph 重放和无写入拒绝。
此分段回退仍有前置 AddNorm 和后继 O/TP 边界；满足下文整层融合条件时优先使用整层路径。

## SWA 验证的分段 O 投影与 TP 归约

SWA 多行验证可显式允许 BF16 MMA 投影，将 O、TP 和残差相加合并到一个 kernel。
当前准入为 SM103、TP8、2～8个连续展平行、O=[4096,1024]，输入/输出为 BF16。
每行独立投影、归约和残差更新，不要求各行属于同一个请求。其他行数、布局、
数据类型和架构沿用原投影/通信路径；普通解码与 DSA 不自动启用这项数值策略。

保留原接口及其数值行为。带投影策略的接口只有显式允许时才选择 MMA，
`orderedProjection` 优先，仍使用原补偿 GEMV或八行 GEMM。MMA 不可用时退回原路径，
原路径的权重辅助缓存、输出布局和启动期准备要求仍然适用。新内核在初始化时统一
检查8个设备的实际 kernel image、PTX 版本及整个 cooperative grid 的驻留能力，
任何设备不支持均保留原实现，不在运行期重新捕图或更换捕获的内核。

MMA 改变本卡投影的 FP32 累加顺序；本卡结果仍先舍入 BF16，通信仍打包两个 BF16，
接收后按 rank 0～7 的顺序求和并舍入 BF16，残差相加的 BF16 边界也保持不变。
沿用已有 mailbox、每行代际计数和图工作区；只在 CTA 的共享内存中暂存输入与部分和，
没有新增常驻权重副本、通信缓冲、依赖库或环境变量。MMA 本身无需 BLAS bias cache，
可直接读取借用的连续行主序权重。

`naive_n05_swa_output_mma` 覆盖2～8行数值、Graph/eager逐位一致、借用权重、
单个rank不满足准入时的集体拒绝、不同形状排队和代际回绕；另保留旧路径与
禁用融合测试。真实激活误差及完整 logits 偏移需分别报告，单算子误差不能替代
生成质量评估。

## SWA 验证的整层融合

SM103、TP8、BF16 的驻留验证路径可把上一层 FFN 残差、输入 RMSNorm、
QKV/RoPE/候选 KV、SWA attention、O 投影、TP 归约与残差相加放入一个
cooperative kernel。后继 post-attention RMSNorm/router 继续使用独立融合算子。
使用原始行主序 BF16 权重、既有工作区和八行 mailbox，不生成权重副本或新增持久缓冲。

算子支持 1～64 个展平查询行；模型默认仅在 1～16 行使用整层融合，超过 16 行
保留原整块 GEMM 分派，避免大批次因查询分块重复读权重而变慢。
每请求候选 offset 为 0～7，允许多个请求、不同候选长度、
失活行及 GPU 指针表换绑。它不表示一个请求支持 64 个连续候选。
1～8 行按 CTA 归一化并用 Tensor Core QK/PV；9～64 行优先逐行归一化一次，
QKV 和 O 投影让每个原始权重片段服务两个 N8 查询块，attention 使用 Tensor Core QK/PV。
归一化向量读取 residual 后仍按原逐线程顺序累加，保留 BF16 舍入边界；QKV/O 从现有
normed/attention 工作区直接读入寄存器，动态 shared memory 为 32 KiB。
任一 rank 不支持该实现时，整组回退原 N8 staging 与标量 QK 路径，继续使用同一个
八行 mailbox；没有新增权重缓存或显存缓冲。所有候选写入完成后才允许相应 attention
读取，最后一次 grid 同步保证更新 hidden 前所有输入读者已退出。
草稿所需上一层特征在加入 attention 残差之前导出，保留 BF16 相加的数值边界。

几何条件为 hidden=4096、每卡 Q=8/KV=1、QK=192/V=128、rotary=64、窗口128，
环形 KV 至少容纳 136 行。整个 TP 组在写入前共同检查形状、类型、容量、布局、别名、
实际 kernel image、共享内存及 cooperative grid 驻留能力。不支持时共同返回分段路径，
补齐延迟残差、输入归一化和草稿特征，继续使用既有 QKV/core/O 逐级回退。
更新 residual 的 MoE 后端不强制延迟，混推、其它 SM 和其它形状保留原来的调用方式。

沿用 `FASTLLM_NAIVE_SWA_FUSION`、`FASTLLM_NAIVE_SWA_QKV_FUSION`、
`FASTLLM_NAIVE_SWA_CORE`；任一关闭均不使用新的整层融合，没有新环境变量或外部库依赖。
能力探测在 TP 初始化时完成；图所需缓冲、通信指针和草稿特征均在启动预热时准备，
请求期间只重放既有图，不增加运行期捕图。

`naive_n05_swa_verify_layer` 和禁用测试覆盖 TP8 数值、草稿特征、不同请求长度、
单卡拒绝导致整组回退，以及一次捕图后的长度变化和 KV 换绑。数值检查按输出行和
实际写入的候选 KV 行计算相对 L2（阈值0.3%），未写 KV 和草稿特征要求逐位一致。
资源准入测试另覆盖可选 kernel 的 image、共享内存及驻留能力失败，确认旧后端仍可用。
BF16 MMA 和归一化归约允许受控数值差异；完整 logits 和采样轨迹应另作模型级检查。


## DSA 验证的多请求调度

SM103 整层融合在 9～16 个展平查询行时使用两组 N8，共享 QKV、Indexer
投影及 O 投影的权重读取。每行的 FP32 累加顺序和 BF16 舍入边界保持原样；
TP 输出仍复用原来的八行 mailbox，并按两段完成通信，不扩展通信存储。

两个请求的有效长度均不超过 16384、且 cooperative grid 能均分时，
Indexer 和 Top-K 使用两个独立的 CTA 子组并行执行。每个子组保留自己的
Top-K 分支和完成代数；即使一个请求为空，或两者分别走 local/grid Top-K，
也不要求两个请求经过相同数量的同步点。其计数器在进入子组前通过全 grid
同步初始化，子组中的 CTA 均由 cooperative launch 保证驻留。
子组临时区把 logit stride 缩到 16K，并复用选择阶段尚未使用的 attention
空间，两个视图仍落在原来的单请求 64K workspace 内。超过 16K、请求数不符
或 grid 不能均分时，设备端自动恢复逐请求 Indexer/Top-K；Graph 重放也能跨越边界。

所有请求的选中索引写入已有 layer workspace 后，attention 按查询行和 split
统一分派。生产阶段不等待其他 CTA，全 grid 发布 partial 后再分派 head/value
归约，避免任务数超过驻留 CTA 数时相互等待。它借用已经失活的 logit 区域，
不新增 GPU allocation、权重副本、环境开关或 serving capture。
输入仍使用各请求独立的 cache、页表和 live length；整体融合的行数上限及
更大 batch 的既有回退保持不变。

naive_n05_dsa_layer_test 覆盖不等长请求、多请求、独立 stream/Graph、TP8、
分页及指针换绑，并重放 16K 和每子组单 tile 的边界两侧，以及两个请求使用
不同 Top-K 分支的情形。误差准则仍为逐行 L2 <= 0.006*reference_L2 + 1e-6。

两个完整的八行请求还可使用八个 attention split，每个 split 最多处理 256 个
选中 token；归约 CTA 覆盖一个 head 的全部 128 个 value 通道。两阶段分别为
128 个任务，减少在驻留 grid 上的第二波任务。partial 的物理 stride 仍为原来
16 个 split，复用原空间；只扩大 CTA shared memory，不新增显存工作区。
更高 shared memory 的可选 kernel 在预热时检查 image 和驻留能力；不满足时，
或请求数/行数不是两个完整八行请求时，继续使用 16 split、64 通道的调度。
这一改变调整 softmax 分段合并顺序，继续使用上述逐行 L2 阈值与独立 stream/TP 测试。

## 草稿 Head 与 context 的请求分组

TP8 融合草稿的 verification composite 将请求按两个一组执行 Head 投影，
同一权重片段服务两个 N8 输入。每请求保持原来的八路 FP32 累加、BF16 舍入、
Markov 七步采样、随机种子和 mailbox。第二组小输入直接读取，复用原 partial
空间；仅 shared memory 多保留一组 logits。完整拒绝采样概率继续异步导出。

prepared context 也按两个请求共享 FC 权重读取，保持每请求四路 FP32 累加顺序；
TP 归约、归一化、五层 KV 投影和写入仍按请求顺序进行。两组 FC 暂存都放入原
context shared memory 中，复用原 lane 工作区。每请求的接受长度、位置和 cache
指针独立；若 cache 或输入/cache 区间存在交叉别名，设备端回退逐请求执行并
在请求间完成全 grid 同步，保留原先的读写依赖。

分组有固定上限，更多请求重复两请求组，奇数尾部用原单请求 kernel；所有设备
必须通过可选 kernel 的 image/shared-memory/驻留探测，否则整组保留原路径。
不新增权重副本、GPU allocation、环境变量或 serving capture。
`tests/naive_n05_draft_fused/head.py` 检查 1～8 请求的采样和导出结果逐位一致；
`context.py` 检查动态接受数、不同请求长度、奇数尾部、缓存历史/边界保护和两类
别名回退，数值阈值仍为逐行相对 L2 <= 0.006。加 `--bench` 可测 composite 入口，
该时间包含提交及跨卡等待，算子纯时间另用 NSYS 分析。

## 多请求验证的分段算子分派

超过整层融合的 16 行边界后，SM103 的分段验证路径按工作量选择 core：

- BF16 环形 SWA、支持的 Q/KV head 比例和候选 offset 保持原准入。
  32 行及以上、`Q heads × rows <= 320` 时优先使用现有逐行 Tensor Core core；
  更大工作量继续使用 query-reuse/bulk 路径。描述符分块和请求独立 KV 绑定不变。
- H4096、256 experts、16 字节对齐的 FP32 Router 权重，在超过 16 行且
  exact-batch 策略允许时，每个 CTA 让 8 行共享 8 个 expert 的原始权重。
  残差/RMSNorm 的 BF16 边界不变；Router FP32 点积改变归约顺序，按单算子
  绝对误差 `<1e-5`、相对 L2 `<1e-6` 校验，并检查测试输入的 Top-K ID 一致。
  小行数、其它架构、形状、对齐和 exact-batch 限制保留原分派。
- DSA cooperative core 内部仍按最多 8 行依次处理。24～31 行且全部缓存
  capacity 不超过 32768 时，选择既有批量 indexer＋attention 路径；更长
  上下文继续使用原 cooperative core，32 行及以上沿用原批量路径。
  分派只使用静态形状/容量，不读取设备上的实时长度，也不在请求期间重新捕图。

这些分派不新增 GPU 工作区、权重副本或环境变量。测试覆盖独立请求、
尾块、32 行边界、较大行数、动态长度、KV/page 换绑及并行 CUDA Graph；
DSA 另检查 64K 容量仍可使用原融合路径。
### DSpark 解码重叠

Naive DSpark 使用 CUDA Graph、attention DP 大于 1 且草稿置信阈值为 0 时，默认开启解码重叠。
当至少两个解码请求满足调度条件时，GPU 会将验证得到的 token 和长度传给下一轮草稿。
仅做 prefill 的服务和不满足条件的请求沿用普通调度。可在启动前设置
`FASTLLM_DSPARK_DECODE_OVERLAP=0` 关闭重叠。

`FASTLLM_NAIVE_ALL_SPECULATIVE_GRAPH_BATCHES=1` 可单独启用逐 batch 抓图。
它会增加预热时间和显存占用，解码重叠也可使用默认的稀疏图档位。

### DSpark 工具约束采样图

CUDA 的非贪婪 DSpark 采样支持 MiMo 工具语法约束，无需额外开关。
同一批次草稿长度一致、采样参数满足现有 CUDA 采样条件时，语法 mask 选择、
采样和状态推进在草稿采样图中完成；工具定义和初始状态是每轮输入，不作为图缓存键。
验证使用草稿各位置保存的分支状态，一次批量应用 mask，避免逐请求上传词表掩码。

语法前端编译为通用的字节状态转移表和去重 token 位图。同 tokenizer、工具定义及
停止规则共享 CPU 编译结果，GPU 按设备缓存表；当前批次持有生命周期租约。
GPU 推测状态不覆盖正式请求状态，只有实际输出 token 才推进后者，拒绝采样仍保留
实际使用的草稿概率。Greedy、有限 Top-k、惩罚项及不满足图条件的批次保留现有回退。

`mimo_tool_grammar`、`mimo_tool_sampling` 和 `token_constraint_cuda` 覆盖 CPU/GPU
掩码一致性、图重放、混合工具定义、非法分支及拒绝位置。独立算子测速可运行
`token_constraint_cuda_test --benchmark`；其耗时仅包含采样和约束处理，不代表模型总耗时。

### 可选的普通投影 FP8

普通投影默认保持模型原始精度。使用现有 `--dtype_config projection-fp8.json`
可显式把主模型的 attention / dense MLP 投影转成逐输出通道 FP8；示例文件内容：

```json
[
  {"key": "^model\\.layers\\.\\d+\\.(self_attn|mlp)\\.[^.]*_proj\\.weight$", "dtype": "fp8_e4m3_perchannel"}
]
```

再加 `--fp8_prefill true`，支持的 CUDA 设备在 prefill 中使用逐 token FP8 激活和
FP8 Tensor Core 计算，输出仍为 BF16。此参数复用已有的 native FP8 开关，不新增环境变量。
`false` 使用 FP8 权重的原有计算路径，`auto` 沿用现有策略；未指定 dtype 配置时，
不会因此量化 BF16 权重。Naive 的 BF16 激活 W8A8 路径仅在显式启用时使用。

上述规则不包含专家、router、embedding、lm_head 或外挂草稿；也可缩小正则范围只选择部分投影。
不支持的 CUDA 版本/设备、形状、Graph 捕获及小批量保留原有权重量化实现。
转换权重和量化激活都会引入数值误差，需要按实际语料评估；关闭激活量化不会还原已量化权重，
恢复原始精度须移除 dtype 配置后重新加载模型。

### SM90 上的 MXFP4 EP8 专家分布

默认按专家编号连续分到八张卡。对有 256 个专家、每次路由选择 8 个专家的模型，
可将 `FASTLLM_SM90_EP_PLACEMENT` 设为 JSON 文件路径。以模型层号的十进制字符串为键，
每个 MoE 层提供 0 到 255 的完整排列。数组下标是逻辑专家编号，值是物理槽位，
每张卡连续持有 32 个槽位。加载时重排权重，推理时沿用模型原有的逻辑路由编号。
