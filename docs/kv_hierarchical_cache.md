# FT KV Cache 分层存储设计

设计目标是让 FT 在 GPU 显存（L1）中保存推理使用的 KV，在本机 CPU 内存（L2）中保留可复用的前缀。
GPU 淘汰某段前缀后，后续请求如果命中 CPU 副本，就可以把这段 KV 加载回 GPU，省去这部分 Prefill 计算。

下面的启动命令是设计示例。各参数的实现与验收进度见[项目待办主表](../project/TODO.md#通用-kv-与实例路由)中的 KV-03 至 KV-05、KV-07 至 KV-09。

<a id="cli"></a>

## 命令行

总开关、主机内存占比、主机内存模式和传输后端沿用 SGLang 的参数名。FT 为传输后端增加 `auto`，并将其设为默认值。写入策略仍为建议项。

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| [`--enable-hierarchical-cache`](../project/TODO.md#kv-03) | 关闭 | 启用分层缓存。别名 `--enable-hicache`，两者均无需附加参数值 |
| [`--hicache-host-memory-fraction`](#capacity) | `0.8` | 自动分配时，限制同一实例在本机所有 Rank 的 CPU KV 缓存合计预算，范围为 `(0, 1]` |
| [`--hicache-host-memory-mode`](#host-memory-mode) | `cache` | 第一阶段仅支持 `cache`，CPU 内存保留可复用的 KV 副本 |
| [`--hicache-write-policy`](#write-policy) | 建议 `write_through` | 选择何时将可复用的 GPU KV 写入 CPU 缓存 |
| [`--hicache-io-backend`](#io-backend) | `auto` | 选择 GPU ↔ CPU 的 KV 搬运方式，可选 `auto`、`direct`、`kernel` |

省略总开关时保留现有 KV 缓存行为，单独指定子参数不会开启分层缓存。以下示例将主机内存预算上限设为 50%，并选择只备份重复使用的前缀。

```bash
ftllm server /path/to/model \
    --enable-hierarchical-cache \
    --hicache-host-memory-fraction 0.5 \
    --hicache-host-memory-mode cache \
    --hicache-write-policy write_through_selective \
    --hicache-io-backend auto
```

<a id="host-memory-mode"></a>

## 主机内存模式

**第一阶段只支持 [`cache`](../project/TODO.md#kv-08)。** 开启分层缓存后，省略此参数与显式指定 `--hicache-host-memory-mode cache` 等效。CPU 内存作为二级缓存，GPU 淘汰前缀后仍可从 CPU 回载有效副本，无需硬盘或其他存储后端。此阶段指定 `buffer_only` 时，启动应报错并提示该模式需要 L3 支持。

**接入 L3 后再支持 [`buffer_only`](../project/TODO.md#kv-09)。** KV 在 GPU 与 L3 之间传输时，CPU 内存只做临时中转。传输完成后即可复用缓冲区，后续请求在 GPU 未命中时从 L3 查找。L3 可使用文件存储或分布式内存池，具体后端另行选型。

<a id="write-policy"></a>

## 三种写入策略

**写入 CPU 和释放 GPU 显存是两个动作。** 直写完成后，GPU 上的 KV 仍可继续使用。写回则把备份推迟到 GPU 需要回收该页时。

| 参数值 | 什么时候写入 CPU | 对推理的影响 |
| --- | --- | --- |
| `write_through`（直写，建议默认） | 首次缓存可复用的 KV 时就提交备份 | 首次使用后即可留下 CPU 副本，一次性前缀也占用传输带宽 |
| `write_through_selective`（选择性直写） | 建议同一前缀首次缓存计 1，另一个请求复用时计 2，达到 2 再提交备份 | 减少一次性写入。若第二次使用前 GPU 已淘汰该前缀，CPU 也没有副本 |
| `write_back`（写回） | GPU 选中要淘汰的 KV 且 CPU 尚无有效副本时才提交备份 | 留在 GPU 的 KV 不必提前传输，回收显存时可能需要等拷贝完成 |

### 同一个前缀在三种策略下的表现

假设三个请求有相同的完整前缀，第二个请求抵达时该前缀还在 GPU。CPU 容量充足，每次传输都在下一事件前完成。

| 事件 | 直写 | 选择性直写 | 写回 |
| --- | --- | --- | --- |
| 请求 1 首次缓存前缀 | 写入 CPU | 只计数 | 留在 GPU |
| 请求 2 复用该前缀 | 已有副本 | 写入 CPU | 留在 GPU |
| GPU 淘汰该前缀 | 释放 GPU 页 | 释放 GPU 页 | 先写入 CPU，再释放 GPU 页 |
| 请求 3 再次命中，CPU 副本仍有效 | 从 CPU 加载 | 从 CPU 加载 | 从 CPU 加载 |

如果跳过请求 2，选择性直写会在 GPU 淘汰时直接丢弃该前缀，下一次使用需要重算。写回仍会尝试备份，即使前缀只用过一次。

<a id="io-backend"></a>

## GPU ↔ CPU 传输后端

`--hicache-write-policy` 决定何时写入 CPU。`--hicache-io-backend` 决定写入和回载时如何搬运 KV。例如选择 `write_back` 和 `direct` 时，GPU 淘汰需要备份的页才发起写回，写回和后续回载都走 DMA 拷贝路径。

| 参数值 | 卸载（GPU → CPU） | 回载（CPU → GPU） |
| --- | --- | --- |
| `auto`（默认） | 使用 DMA | 按主机内存条件、数据块大小、对齐和批量选择 DMA 或 GPU 搬运算子 |
| `direct` | 强制使用 DMA 拷贝路径 | 强制使用 DMA 拷贝路径 |
| `kernel` | 强制由 GPU 线程执行搬运算子 | 强制由 GPU 线程执行搬运算子 |

`auto` 回载时，只有 GPU 能直接访问锁页主机内存、搬运算子可用、数据块较小且对齐、同批拷贝任务足够多时，才选择 `kernel`。其余情况走 `direct`。显式指定的后端不可用时，应报告原因，避免静默切换。

vLLM 在 H100 上采用的参考条件是单块小于 28 KiB、大小按 8 字节对齐、每批至少 16 个拷贝任务。FT 的切换阈值留待目标 GPU 实测确定。参考 [cuda.py:29–38](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/cpu/platforms/cuda.py#L29-L38)、[cuda.py:78–88](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/cpu/platforms/cuda.py#L78-L88) 和 [cuda.py:174–196](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/cpu/platforms/cuda.py#L174-L196)。

<a id="capacity"></a>

## 主机内存预算

自动分配时，先按主机可用内存和容器限制确定可用量，扣除系统预留，再乘以 `--hicache-host-memory-fraction`。这个结果是本机预算上限，实际分配量可以更小。

例如扣除预留后有 100 GiB 可用内存。同一实例在这台机器上有 4 个 Rank，若均分预算，结果如下。

| 占比 | 本机合计上限 | 每个 Rank 的预算 |
| --- | ---: | ---: |
| `0.8`（默认） | 80 GiB | 20 GiB |
| `0.5` | 50 GiB | 12.5 GiB |

同一台机器上独立启动的多个实例需要分别规划预算。FT 的系统预留量和多实例间如何协调仍待讨论。

## 前缀查找与回载

1. 先查 GPU，直接复用已匹配的前缀。
2. 对 GPU 缺少的后续前缀查 CPU。命中时先分配 GPU 目标页，再将 KV 从 CPU 拷回 GPU。
3. 拷贝完成后才允许计算读取目标页。两级均未命中的部分执行 Prefill。
4. 达到写入条件时，跳过已有有效副本或正在备份的 KV。传输期间保护源页和目标页，拷贝成功后才将 CPU 副本标记为可用。

比较三种策略时，建议在相同请求序列下记录 GPU → CPU 的写入量、CPU → GPU 的回载量、从 CPU 复用的 Token 数和首 Token 延迟（TTFT）。只看 CPU 命中率无法判断节省的计算能否抵消传输开销。

## 已讨论的扩展选项

下表归纳 SGLang 的相关配置，供 FT 后续选型。它们尚未纳入上面的 FT 命令行方案。

| 设计问题 | 参考参数和取舍 |
| --- | --- |
| 手动指定容量 | `--hicache-size` 按 Rank 指定 GB，正值优先于 `--hicache-ratio`。后者按每个 Rank 的 GPU KV Token 容量设置倍数。SGLang 仅在 size 为 0 且未传 ratio 时自动分配，显式传 ratio 为 0 也会关闭自动分配 |
| 数据如何排列 | `--hicache-mem-layout` 决定 CPU 端的物理布局。下例比较三种常见布局 |
| 每页多少 Token | SGLang 用 `--page-size` 控制分页粒度。FT 已有 [`--page_size`（util.py:539）](../tools/fastllm_pytools/util.py#L539)，是否增加同名连字符别名待讨论 |

### 同一批 Token 的三种布局

模型有 A、B 两层，输入共 4 个 Token，每页 2 个 Token。只画 K 的排列，省略 Head 等维度。A1 表示第 1 个 Token 在 A 层的 K，B1 表示同一 Token 在 B 层的 K。

| CPU 布局 | 内存中的先后顺序 |
| --- | --- |
| `layer_first` | A 层 `[A1 A2] [A3 A4]`，B 层 `[B1 B2] [B3 B4]` |
| `page_first` | 第 1 页 `[A1 B1 A2 B2]`，第 2 页 `[A3 B3 A4 B4]` |
| `page_first_direct` | 第 1 页 `[A1 A2 B1 B2]`，第 2 页 `[A3 A4 B3 B4]` |

三种布局中第 1 页都对应 Token 1 和 2。若只搬运这一页 A 层的数据，`page_first` 中 A1 和 A2 之间隔着 B1，`page_first_direct` 中两者相邻。

### 其他待讨论的策略

- 备份范围是否仅限 Prompt，还是也保留后续对话可能复用的 Decode KV。
- CPU 缓存满时如何选择淘汰对象，例如按最近使用时间淘汰（LRU），或按复用情况动态调整（ARC）。
- 回载时是否为每个调度步设置同步加载预算，让较小的命中请求有机会当步参与计算。
- [PD 分离场景下的 KV 分层缓存（KV-06）](../project/TODO.md#kv-06)将单独讨论，涉及 P、D 两端的缓存配置和 KV 交接。

## 设计依据

- [SGLang HiCache 设计说明](https://docs.sglang.io/docs/advanced_features/hicache_design)及参数定义 [memory.py:109–165](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/arg_groups/fields/memory.py#L109-L165)。
- 自动分配条件见 [hicache_hook.py:167–176](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/arg_groups/hicache_hook.py#L167-L176)，CPU 布局见 [mha.py:405–418](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/mem_cache/pool_host/mha.py#L405-L418)。
- SGLang 按缓存树节点计数。阈值见 [unified_radix_cache.py:766–772](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/mem_cache/unified_radix_cache.py#L766-L772)，计数与淘汰见 [unified_tree_core.py:1285–1303](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L1285-L1303) 和 [unified_tree_core.py:2118–2133](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L2118-L2133)。
