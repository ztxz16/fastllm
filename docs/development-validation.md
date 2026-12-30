# 开发与验证记录

这页整理可长期维护的开发结论和验证入口，方便维护者、部署人员和自动化 agent 快速判断一项改动是否已经有回归覆盖。它不是逐轮实验日志：临时命令、原始日志、profiler 波形和未采用的方案放在仓库外的实验归档中，最终性能数字写入对应的 Benchmark 页面。

## 文档分工

| 需要查什么 | 入口 | 内容边界 |
| --- | --- | --- |
| 自动部署和模型选择 | [Agent 部署速查](model-deployment-agent.md) | `--auto` 默认流程、资源限制、手动覆盖和验收步骤；建议先交给 agent 阅读 |
| 自动规划器的规则 | [混合推理自动规划](hybrid-auto.md) | 设备选择、MoE/PLE/Engram 放置、缓存预算和回退条件 |
| 单个模型的参数与限制 | 各模型部署指南 | 当前支持范围、手动命令、格式限制和已知风险 |
| 最终性能结论 | [Benchmark 索引](benchmark.md) 及 `docs/benchmarks/` | 硬件、权重格式、源码版本、输入输出长度、缓存设置、计时口径和限制 |
| 可执行正确性回归 | `test/`、CTest | 数值对齐、启动器、下载器、算子和 API 回归 |
| 版本变更 | [版本日志](version.md) | 面向发布的功能和兼容性变化 |

## 当前模型验证入口

| 模型簇 | 部署说明 | Benchmark / 回归 |
| --- | --- | --- |
| Muse Glimmer 1.5 | [Muse 部署指南](muse_glimmer.md) | `fractional_q4`、`fractional_q4_cuda`、`muse_gguf`、`muse_gguf_cuda` 和并发脚本 |
| Mistral 5 Nano | [Nano 部署指南](mistral5-nano.md) | `mistral5_nano`、`mistral5_nano_sampling` 和 HTTP 回归 |
| MAGI-2 NVFP4 | [视频生成](magi2.md) | `magi2_options`、`magi2_kernels` 和 FFmpeg 解码 |
| Qwen3.8 27B | [Qwen3 部署指南](qwen3.md) | [Qwen3 Benchmark](benchmarks/qwen3.md)、[DFlash2](benchmarks/qwen38_27b_dflash2.md) |
| Qwen3.8-Flash-Next GSQ / NVFP4 | [Flash-Next 用户手册](qwen3.8-flash-next/README.md) | [Qwen4-Exp Benchmark](benchmarks/qwen4_exp.md) |
| DeepSeek V4.1 Flash | [DeepSeek V4.1 说明](deepseek_v41.md) | [V4.1 Benchmark](benchmarks/deepseek_v41.md)、CPU fixture 和 DSpark 回归 |
| GLM-5.3-Flash | [GLM-5 部署指南](glm5.md) | [GLM Benchmark](benchmarks/glm5.md)、CUDA/NUMA/缓存回归 |

自动部署相关的可执行覆盖主要位于 `test/api/test_auto_config.py`、`test/api/test_launcher.py`、`test/api/test_launcher_webui_browser.py` 和 `test/api/test_modelscope_download.py`。模型算子和数值边界测试继续按模型指南列出的 CTest 或 Python fixture 执行。

## 五个模型后端的联合验证

单卡验证环境为 Linux、RTX PRO 5000 Blackwell（SM120）、CUDA 13.5、Python 3.12。LLM 和视频生成使用独立构建目录。验证前限制 `CUDA_VISIBLE_DEVICES`，确保测试进程只看得到所选 GPU。

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=ON \
  -DCUDA_ARCH=120 -DFASTLLM_LLM_CUDA_PTX=OFF -DUNIT_TEST=ON -DUSE_NUMAS=ON
cmake --build build -j 8 --target fastllm_tools fractional_q4_test muse_gguf_test \
  mistral5_nano_test mistral5_nano_sampling_test qwen4_gguf_test \
  qwen4_streaming_weights_test cuda_dsv41_mxfp4_batch_test deepseekV41FullDecodeRegression
ctest --test-dir build --output-on-failure -R '^(fractional_q4(_cuda)?|muse_gguf(_cuda)?|mistral5_nano(_sampling)?|qwen4_(gguf|streaming_weights)|cuda_dsv41_mxfp4_batch|deepseekV41Full(Verify|Decode).*)$'
```

按照 [MAGI-2 构建说明](magi2.md) 增加 `-DBUILD_MAGI2=ON`，再构建测试目标 `magi2_kernels` 和 `magi2_options`，执行 `ctest --test-dir build -R '^magi2_' --output-on-failure`。生成文件需同时检查视频和音频流，单步生成只用于验证链路。

单卡回归不能覆盖 TP、P2P 或多机通信。跨 SM 仅编译部分目标时要记录具体架构和目标，勿据此推断其他显卡的实测速度。对比推测与普通解码时，先核对相同前缀下的 logits、贪心 token 和各请求的 KV 长度，再记录速度。

### 双卡回归

用两张空闲卡实测，先按机器情况设置 `CUDA_VISIBLE_DEVICES` 和各模型目录。记录两卡的显存占用、实际通信方式、编译选项和是否启用图捕获。Python 使用本次构建的 `ftllm`。Muse 的固定输入、长短混批和分数对照命令见 [Muse 性能复测](muse_glimmer.md#cuda-性能复测)。

```bash
export CUDA_VISIBLE_DEVICES=0,1
cmake --build build -j 6 --target deepseekV41TpRegression deepseekV41FullDecodeRegression \
  deepseekV41EngramProjectionRegression deepseekV41EngramRegression \
  qwen4_gguf_test cuda_qwen4_tp_mtp_sampling_test qwen4TpSamplingRegression qwen4TpMtpCollectiveRegression
ctest --test-dir build --output-on-failure \
  -R '^(qwen4_gguf_tp_load|deepseekV41(Tp|AttentionLocality|EngramProjection|Engram|SharedProjection)|cuda_qwen4_tp_mtp_sampling|qwen4TpSampling|qwen4TpMtpCollective)$'
PYTHONPATH="build/tools:$PYTHONPATH" python test/basic/test_mistral5_nano.py "$NANO" --peer 1
compute-sanitizer --tool memcheck --error-exitcode 5 build/fractional_q4_test --cuda
```

`qwen4TpMtpCollective` 需要至少四张卡。记录 CTest 的跳过项。使用真实权重时，Qwen4 分别测试 FP8 和 GGUF 搭配匹配的 MTP，DeepSeek V4.1 Flash 需额外验证 CPU 专家混推和 DSpark，检查变长请求的结束和补位。

MAGI-2 可在媒体构建目录运行 `src/models/magi2/magi2_placement "$MAGI" 2 4 --stream-weights`。该用例比较两卡加 CPU 的专家计算、完整注意力和稀疏注意力，完整音视频生成还需单独验收。

## Benchmark 记录要求

新增或更新一组数字时，正文至少记录：

1. GPU 型号、数量、可见设备和主机内存；
2. 权重仓库、量化格式、分片路径和 FastLLM 源码版本；
3. 输入长度、输出长度、批大小、线程数和 warmup 方法；
4. `--auto` 的实际规划结果，或完整的手动启动命令；
5. `moe_cuda_cache`、`moe_cpu_cache`、prefix/history cache、MTP/DSpark、Graph 和 chunked prefill 设置；
6. TTFT、prefill、decode 的计时口径，以及未覆盖的场景。

同一配置重新测量时，更新原结论并保留源码版本和测量范围；不要在部署文档中追加逐轮优化日记。没有源码版本的旧结果要明确标记为历史参考，不能写成当前 HEAD 的性能。

## 提交前检查

部署器改动应在安装了 FastAPI、Uvicorn、requests 和 httpx 的测试环境中执行以下回归。浏览器测试还需要 Playwright 与 Chromium（`python3 -m playwright install chromium`）；未安装时该组会跳过，不能把跳过计为通过。

```bash
git diff --check
PYTHONPATH=test/api python3 -m unittest \
  test.api.test_auto_config \
  test.api.test_hybrid_auto \
  test.api.test_moe_cuda_cache_cli \
  test.api.test_launcher \
  test.api.test_launcher_webui_browser \
  test.api.test_modelscope_download
```

如果修改了 CUDA、模型算子或权重格式，还要运行对应的 `ctest --test-dir <build> ...` 回归，并在 Benchmark 或模型指南中记录实际构建配置。只修改文档时，`git diff --check` 和链接/命令检查即可；不要为了文档变更伪造性能数字。
