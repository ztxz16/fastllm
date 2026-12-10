# 可选 CUDA 低比特 prefill 路径

原有 decode 权重格式与 W8A16/W4A16 路径保留。本功能增加 W8A8/W4A4 prefill；激活量化会引入数值误差，仅在 SM120 已验证的单卡和 TP 分片形状上默认开启。FastLLM 中间张量为 FP16。

## Qwen4-35B-A3B 的 NVFP4 路由专家

| 启动参数 | SM120 单卡路由专家的计算路径 |
|---|---|
| 省略 `--moe_atype` | 原版 NVFP4 专家使用 W4A16，激活保留 FP16 |
| `--moe_atype nvfp4` | 专家输入和 SwiGLU 输出量化为 FP4，down 按固定 top-k 顺序在 FP32 中归约 |
| `--w4a4` 或 `--moe_atype nvfp4-fast` | 相同的 W4A4，在较大的专家批量上允许 FP32 原子归约。加法顺序可变，接近并列的 token 可能改变 |

在支持 TMA 的 SM120 上，两种 W4A4 模式都只保留一份原生专家权重。对于支持的 top-8 路由和 FP32 输出，prefill 和推测验证都按本次专家调用的实际行数分派。少于 96 行走 W4A16，达到 96 行走 W4A4。固定 7 个草稿时，每个请求验证 8 行，满 12 个请求即可切换。CUDA Graph 回放使用捕获时选定的路径。

这个参数只控制路由专家。稠密投影、共享专家、词表头和 KV 各自沿用原有精度策略。离线转换的 FP8 稠密检查点以转换后的权重精度为基准。

## 默认策略与显式开关

以下三个开关未设置时使用自动白名单，显式 `0` 禁用，显式 `1`（或 `true`）允许其他受支持 SM/形状尝试，但仍须通过所有 CanRun 检查。其他值按禁用处理。

| 开关 | 自动开启范围（仅 SM120，即 compute capability 12.0） |
|---|---|
| `FASTLLM_CUDA_NATIVE_FP8_PREFILL` | M=32..4096。列并行 K=5120，N=16384、14336、34816 或各自的一半；行并行 N=5120，K=6144、17408 或各自的一半。M=16..31 还支持 (5120,3072)、(7168,5120)，M=17..31 支持 (8192,5120) |
| `FASTLLM_CUDA_NATIVE_NVFP4_PREFILL` | 原生布局 M=9..4096。gate/up 为 K=5120、N=34816 或 17408，down 为 N=5120、K=17408 或 8704。需要运行时重排的 Marlin 权重仅在完整宽度、M≥256 时自动尝试，后续布局及对齐检查仍适用 |
| `FASTLLM_CUDA_GDN_PREPARE_WY` | [batch,heads,chunks,chunkSize,headDim]=[1,48,1..64,64,128] |

分派按本地矩阵形状、设备和布局选择。其他 SM 和未列出的形状保留手动开启。对表中 NVFP4 权重，`FASTLLM_CUDA_NVFP4_NATIVE_LAYOUT` 未设置时沿用 NVFP4 prefill 策略。显式设为 `0` 可关闭原生布局，设为 `1` 仍需满足设备、权重和布局检查。

## 手动启用

```bash
export FASTLLM_CUDA_NATIVE_FP8_PREFILL=1
export FASTLLM_CUDA_NATIVE_NVFP4_PREFILL=1
export FASTLLM_CUDA_GDN_PREPARE_WY=1
ftllm server /path/to/Qwen3.8-27B-NVFP4 --max_batch 1 --mtp 0 \
  --kv_cache_dtype fp8_e4m3 --tokens 16384 --prefix_cache false \
  --chunked_prefill_size 2048
```

符合条件的本地权重在图捕获前重排一次。转换通过临时空间校验缩放因子，成功后写回原权重的显存分配。后续投影直接读这份布局，权重移回 CPU 或改变形状时恢复原布局。其余权重沿用各自的 Linear 路径。

## 条件及回退

| 路径 | 条件 | 回退 |
|---|---|---|
| FP8 cuBLASLt | CUDA >=12.8，SM89+，M=16..4096，N/K 为16倍数；row FP8 权重、FP16输入输出 | 原 W8A16 路径 |
| NVFP4 cuBLASLt | CUDA >=12.8，SM10x/12x，GEMM 行数为 128..4096 且为 128 的倍数，原生布局可在激活侧补齐行数，N为128倍数、K为64倍数 | 原 Marlin 路径 |
| NVFP4 TMA融合 | SM120；M=256..4096，支持尾块；gate/up+SwiGLU N=34816 或 17408,K=5120；down+residual N=5120,K=17408；无 bias | 上述通用 cuBLASLt，再回退原权重布局对应的 Linear 路径 |
| GDN prepare | SM80+，FP16 dense，chunk64、K/V head128；非 ragged、未启用已有 Triton GDN 路径 | 原 KKT、mask、逆三角、WY/WU 完整路径 |
| gated RMSNorm | 原 FP16 head128 路径，每 CTA 4 行；行内归约顺序不变 | 小行数使用每 CTA 1 行 |

所有路径还检查指针、维度、设备、布局、对齐、别名和可用编译镜像。cuBLASLt 路径需要可用算法和足够的固定 scratch。支持图捕获的低比特投影使用图专属的临时空间，需要 cuBLASLt 计划的路径须先预热。

原生布局的融合 gate/up＋SwiGLU 和 down＋残差按投影输入行数分派。1～16 行使用 W4A16，17～64 行在可用的原生路径中额外量化激活残差，两份分量均可放进一个 128 行 tile。自 65 行起使用单分量 W4A4。这里的行数包括同一请求里的所有验证位置。

Block 的 CanRun 检查结构条件，Run 内仍允许在写出结果前因库算法或描述符不可用而回退；kernel 启动错误抛出，不能在写过 residual 后静默重复计算。

`FASTLLM_CUDA_NATIVE_NVFP4_TMA=0` 禁用 TMA 特化；只有父开关允许（自动白名单或显式 `1`）时 TMA 才可能运行。
`FASTLLM_CUDA_GDN_NORM_MULTIROW=0` 恢复原单行 gated norm。

每 GPU 的 cuBLASLt 状态使用互斥锁和 CUDA event 协调跨 stream scratch；预热时预留 32 MiB workspace 和 384 MiB scratch，进入服务后不增长。形状算法在首次使用时选择，测速必须预热。

## 实现与来源

FP8 逐 token E4M3 激活量化；NVFP4 使用 block16 E2M1 数据、E4M3 block scale 和逐 token global scale。通用 GEMM 使用 FP32 输出中间缓冲，避免在恢复缩放之前 FP16 溢出，随后融合缩放、SwiGLU 或 residual。

TMA 特化使用自包含的手写 CUDA 内核，将缩放及 SwiGLU/residual 融合到矩阵乘尾部，支持 FP16 输出；不依赖外部推理引擎的算子源码。不同 FP32 累加顺序可能在 FP16 舍入边界产生少量差异。

GDN prepare 融合 KKT、cumsum/decay/mask、分块三角逆和 WY/WU。三角逆使用 TF32×3 乘积以控制误差；WMMA accumulator 经共享内存转换，不依赖不同 fragment 类型的内部元素排列。

## 验证

```bash
CUDA_HOME=/path/to/cuda-13.1 CUDA_VISIBLE_DEVICES=0 \
  python3 test/cuda/native_prefill/run.py --arch 120f --tma
```

测试包含 FP8/NVFP4 量化参考、SwiGLU/residual、TMA/cuBLASLt 对照、decode/graph/不支持尺寸回退、GDN prefix/decay 和 compact scratch 别名。GPU 测试需串行在空闲设备运行。

使用 CUDA 13.1.80，在 SM120 RTX 5090 上完成运行验证。通用源文件另通过 SM75/80/86/89/90/100/120/121 编译检查；不代表已在这些硬件上实测。TMA 单独使用 compute_120f/sm_120f 编译。

整模型 2K/8K、每组33个 teacher-forced token 的 logits 抽样用于发现明显数值问题，不替代完整困惑度/下游质量评估。因此自动开启仅限上述 SM120 形状，其他 SM 仍保持 opt-in。

## 仅关闭 Marlin 的回退对照

FP16 激活路径默认原地转换 NVFP4 权重。启动进程前设置 `FASTLLM_CUDA_NVFP4_MARLIN=0` 可关闭 Marlin 转换。若需要原始布局作对照，还须关闭上述自动原生布局。已转换的权重需要对应的 kernel 读取，切换布局时需要重启服务。

这是原始格式 GEMV / 解量化后 FP16 GEMM 的回退对照，当前不等价于原生 NVFP4 TMA prefill。设置 `FASTLLM_CUDA_FP8_MARLIN=0` 可同时禁用 FP8 Marlin（SM120上默认已关闭）。不引入任何权重副本缓存。

## SenseNova-Loop-9B 的 BF16 激活、NVFP4 权重 decode

在 SM120 上，使用 `FASTLLM_CUDA_NVFP4_MARLIN=1 ftllm server <模型目录> --mtp 0`，可为单请求和批量文本 decode 启用 Marlin。紧凑 BF16 路径默认保留原布局。显式启用后，prefill 仍读取原权重，decode 另缓存一份 Marlin 权重，该模型约增加 3.62 GiB 显存。由于 FP32 归约顺序不同，对比 batch 和单请求 logits 时应使用相同设置。

使用 `--mtp 1` 或 `--mtp 2` 可启用模型自带的草稿头。设置 `FASTLLM_QWEN35_MTP_PROFILE=1` 后，每条使用 MTP 的 SenseNova 请求结束时会打印提议数、接受数和按位置统计的接受数。

## SenseNova-Loop-9B 的 FP8 文本 prefill

`igerry/SenseNova-Loop-9B-FP8` 的权重是 E4M3。默认以 BF16 激活计算。关闭 MTP 时，2 到 8 个等长请求可以共享展开后的 BF16 权重，每条请求沿用单独 prefill 的 GEMM 形状。此路径要求每条输入至少 128 tokens，合计最多 4096 tokens。

在 SM120 上，启动服务时传入 `--fp8_prefill true` 可在支持的 prefill 形状上启用 W8A8。该路径按 token 量化激活，直接读取 E4M3 权重与独立的行 scale，再用 FP32 累加并输出 BF16。激活量化会改变 logits。进程首次遇到某个矩阵形状时会对 cuBLASLt 候选算法测速，重启后可能选中不同算法，贪心输出也可能随之变化。

## SM120 共用 NVFP4 权重布局

原生布局将 NVFP4 权重存为 E2M1 codes、cuBLASLt tiled E4M3 scales 和 global scale。首次转换要求归当前设备拥有的稠密权重或分片、FP16 输入输出、NVFP4 block16、可用的 SM120+ 编译镜像和同步预热阶段。支持的形状及自动策略见上表。E4M3 scales 通过还原检查后才覆盖原始数据。转换期间临时缓冲最多约 100 MB，安装后释放。

小批量融合投影直接读取同一份权重。未命中融合路径时，Linear 仍能从原生布局执行 GEMV 或分块解量化 GEMM，后者最多请求 32 MiB 临时空间。大批量低比特投影按 kernel 对齐要求补齐计算行数，输出只写真实行。

`Data` 只增加布局标记，不增加权重缓存指针。复制保留布局信息；迁回 CPU、reshape/resize 和 expansion 前恢复原始格式；释放清除标记。不能直接对 tiled 权重调用 `FakeFrom` 创建原始字节切片，必须先恢复源权重，接口会显式拒绝错误用法。

回归覆盖 pack/restore、M=1/2/3/8 GEMV、graph replay、两个实际 K 特化、M=9/17/63/127/129/255 的补齐和输出边界，以及原生布局 prefill 与 cuBLASLt 对照。`native-layout-lifecycle.cpp` 另链接构建好的 `libfastllm_tools.so`，检查复制、CPU 迁移和 reshape。测试在空闲 GPU 上串行执行。


## SM120 手写融合 prefill

开启 NVFP4 native prefill 后，符合条件时默认使用手写 kernel。需要对照 cuBLASLt 时，统一设置 `FASTLLM_CUDA_NATIVE_NVFP4_TMA=0`。

支持 SM120、M=256..4096（包括非整倍数尾块）、gate/up N=34816 或 17408、K=5120 的 SwiGLU 融合，以及 down N5120 K17408 的 residual 融合。要求无 bias 且指针对齐。图捕获和图预热仅在原生布局的 gate/up 路径使用这项特化，要求按 256 行对齐后的行数大于 256，且有效行数至少占 7/8。其余情况继续检查 cuBLASLt 或对应布局的 Linear 路径。

复用原有权重与固定 scratch，没有新增常驻权重副本。activation scale 按 256 行 tile 预留容量，量化只写实际行；尾块 kernel 不读取无效行。

`test/cuda/native_prefill/run.py --arch 120f --tma` 使用 cuBLASLt 作为独立数值参考，并包含 `native-fresh-test`，覆盖量化、native weight layout、原地 residual、379/487/775 等尾块及小 M/非融合模式回退。测试不要求逐位相等。

真实模型首层 down 回放中，379/775 行分别有5/2个 FP16 输出与 cuBLASLt 不同，最大绝对差3.05e-5/6.10e-5，相对RMS误差约2e-7；双精度参考表明差异来自FP32累加顺序及FP16舍入。多层低比特量化可能放大差异，因此不承诺任意长度的最终logits或生成文本逐位一致。
