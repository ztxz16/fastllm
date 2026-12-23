# FastLLM

[中文](README.md) · [Quick start](#quick-start) · [`--auto` tuning](docs/auto_en.md) · [Documentation](docs/README_EN.md) · [Benchmarks](docs/benchmark_en.md) · [Changelog](docs/version_en.md)

FastLLM is an inference engine for running and serving language, image-generation, and video-generation models locally. Its C++ runtime does not depend on PyTorch. It supports dense and MoE models, GPU/CPU/NUMA/disk hybrid inference, and multi-GPU deployment.

- **Automatic deployment:** `--auto` plans devices, memory, expert caches, and context capacity, with optional overrides.
- **Browser launcher:** download models, save profiles, inspect logs, and use chat or agents in Studio.
- **Compatible APIs:** OpenAI Chat Completions, Responses, and Anthropic Messages.
- **Multiple weight formats:** Safetensors, FastLLM, AWQ, supported GGUF models, and EXL3. DeepSeek-V4.1-Flash supports original checkpoints and Unsloth / GSQ-RCO quantizations; see [formats and deployment](docs/deepseek_v41_en.md#models-and-weight-formats).
- **Image and video generation:** MiniMax-H3, Pika H3 Flex, MiniMax-H3-Image, and Qwen-Image-2.1 have native inference and HTTP APIs. See the [image and video guide](docs/image-video_en.md) for launchers, quantization, multi-GPU use, and API examples.

## Quick start

### Installation

Linux / Windows with NVIDIA GPUs:

```sh
python -m pip install -U ftllm
```

<details>
<summary>First-time Windows dependencies</summary>

```sh
python -m pip install https://www.modelscope.cn/models/huangyuyang/fastllmdepend-windows/resolve/master/ftllmdepend-0.0.0.2-py3-none-win_amd64.whl
```

</details>

For AMD GPUs, see [ROCm installation (Chinese)](docs/rocm.md). For CPU-only and other platforms, see [building from source](docs/deployment_en.md#build-from-source). Installation help is in the [FAQ (Chinese)](docs/faq.md).

### Browser launch

For multiple independent replicas on one Linux host, `ftllm deploy` adds background
process supervision and streaming request routing while reusing native server arguments.
Existing `ftllm serve/server` behavior is unchanged. See [deployment configuration](docs/deploy.md).

~~~bash
# API server, listening on 0.0.0.0:8080 by default
ftllm server Qwen/Qwen3-0.6B

# Command-line chat
ftllm run Qwen/Qwen3-0.6B

# WebUI, connected to the API server above; listens on 127.0.0.1:1616 by default
ftllm webui --api_base http://127.0.0.1:8080/v1
~~~

Run the browser deployment launcher directly:

```sh
ftllm
```

Select a model → choose Automatic configuration → save and start. Expand Resource limits or Model parameters only when needed. Once ready, open Studio to chat. See the [launcher guide](docs/launcher_en.md).

### Command-line launch

Replace the path with a local model directory or supported GGUF file. Hugging Face repository IDs also work:

```sh
ftllm server /path/to/model --auto
```

`--auto` currently supports selected models on Linux with NVIDIA CUDA. Other platforms and models use [manual deployment](docs/deployment_en.md). The default local service URL is `http://127.0.0.1:8080`.

Append only the options you want to change. For example, a 32K session window and at most 2 concurrent requests:

```sh
ftllm server /path/to/model --auto --max_context_length 32768 --max_batch 2
```

See the [`--auto` tuning guide](docs/auto_en.md) for memory budgets, expert caches, chunks, speculative decoding, and fast prefill. Use `ftllm run` for CLI chat, `ftllm tui` for the terminal wizard, and `ftllm bench` for benchmarks.

### Call the API

You can set a service name and API key at startup:

```sh
ftllm server /path/to/model --auto --model_name local-model --api_key local-key
```

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer local-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"local-model","messages":[{"role":"user","content":"Hello"}],"stream":false}'
```

For standalone chat, run `ftllm webui --api_base http://127.0.0.1:8080/v1 --api_key local-key`. Reasoning, tool calling, and multimodal features depend on the model.

## Model deployment guides

| Model | Guide |
| --- | --- |
| Qwen4-Exp / Qwen3.8-Flash-Next | [Flash-Next user guide](docs/qwen3.8-flash-next/README_EN.md) |
| Muse Glimmer 30B FP8 | [Deployment and tests (Chinese)](docs/muse_glimmer.md) |
| Qwen3.5 / Qwen3.6 / Qwen3.8 | [Qwen guide](docs/qwen3_en.md) |
| DeepSeek-V4 / V4-Flash | [DeepSeek-V4 guide](docs/deepseek_en.md) |
| DeepSeek-V4.1-Flash 1017 (original / Unsloth / GSQ-RCO / EXL3) | [Formats, automatic deployment, and DSpark](docs/deepseek_v41_en.md) |
| Kimi-K3 | [Kimi-K3 guide](docs/kimi_k3_en.md) |
| GLM-5 / GLM-5.3-Flash | [GLM-5 guide](docs/glm5_en.md) |
| Dots3-Note / Laguna | [Dots3-Note](docs/dots3_note_en.md) · [Laguna](docs/laguna_en.md) |
| MiniMax-H3 / Pika H3 Flex | [Video generation, keyframes, and references](docs/image-video_en.md#video-minimax-h3--pika-h3-flex) |
| MiniMax-H3-Image | [Image generation and reference editing](docs/image-video_en.md#images-minimax-h3-image) |
| Qwen-Image-2.1 | [Image generation, editing, and HTTP service](docs/image-video_en.md#images-qwen-image-21) |

Other models are listed in the [support list (Chinese)](docs/models.md). For agent-assisted deployment, provide the [model and option reference (Chinese)](docs/model-deployment-agent.md). Measured speed depends on hardware, workload, and quantization; see the [benchmarks](docs/benchmark_en.md).

## Common options

Start with [`--auto` options and effects](docs/auto_en.md). For fixed devices or model-specific settings, use the [manual option reference](docs/deployment_en.md#common-options). `ftllm server --help` is authoritative for the installed version.

[Device settings](docs/deployment_en.md#model-device-and-precision) · [Decoding, templates, and tools](docs/deployment_en.md#decoding-templates-and-tool-calling) · [Download and export](docs/deployment_en.md#model-formats-download-and-export)

## Build from source

See the [source-build instructions](docs/deployment_en.md#build-from-source) for C++ / CUDA / CPU builds, and the [FAQ (Chinese)](docs/faq.md) for platform troubleshooting.

## Documentation

- [All documentation](docs/README_EN.md) · [Launcher and Studio](docs/launcher_en.md) · [Agent integrations (Chinese)](docs/launcher-agents.md)
- [Hybrid inference (Chinese)](docs/mixforward.md) · [Expert caches (Chinese)](docs/cuda-expert-cache.md) · [Context extension (Chinese)](docs/context-length-extension.md)
- [Development and validation (Chinese)](docs/development-validation.md) · [Custom models (Chinese)](docs/custom.md) · [Custom operators (Chinese)](docs/custom_op.md)
- [Stable changelog](docs/version_en.md) · [Nightly (Chinese)](docs/nightly.md)

## Community and contributing

Report problems through [Issues](https://github.com/ztxz16/fastllm/issues) and contribute through [Pull Requests](https://github.com/ztxz16/fastllm/pulls). Deployment discussion QQ group: `831641348`.

<details>
<summary>User and developer WeChat groups</summary>

User discussion (usage and deployment):

<img src="docs/wechat_group0.jpg" width="220" alt="FastLLM user WeChat group QR code">

Developer community (contributions and development):

<img src="docs/develop-group.png" width="220" alt="FastLLM developer WeChat group QR code">

</details>

FastLLM is licensed under the [Apache License 2.0](LICENSE).

## Acknowledgements and references

<details>
<summary>Open-source projects and references</summary>

FastLLM uses or draws implementation ideas from the following projects and articles:

- [PyTorch](https://github.com/pytorch/pytorch) for low-level operator implementation ideas.
- [Transformers](https://github.com/huggingface/transformers) for model architectures and reference implementations.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) and [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) for GGUF quantization formats and kernels.
- [Strata](https://github.com/Niko1221/Strata) for some operators.
- [ExLlamaV3](https://github.com/turboderp-org/exllamav3) (Turboderp, MIT): the original reference for the EXL3 format, codebooks, trellis decoding, and tensor-core tile decoding. Its [MIT license](third_party/maya_exl3/LICENSE.exllamav3) is retained.
- [Project Maya](https://github.com/mw00/project-maya) (MIT): the direct source of FastLLM's imported EXL3 CUDA kernels, adapted by Maya from ExLlamaV3 and further integrated and optimized by FastLLM. The [Maya license](third_party/maya_exl3/LICENSE) is retained. See the [EXL3 provenance notice](third_party/maya_exl3/NOTICE.txt) for the import revision, original hashes, attribution chain, and local changes. EXL3 CPU and portable CUDA fallback operators are independently implemented in FastLLM. Only the CUDA kernels and required headers are vendored; an external Maya checkout, Python package, or inference runtime is not required. See the [operator policy](docs/kernel-policy.md) for selection.
- [KVMem / kvmem-llama.cpp](https://github.com/kvmem/kvmem-llama.cpp) for design ideas behind tiered KV caching and content-based retrieval, including a bounded GPU working set, host-backed KV storage, and pre-RoPE mean-K retrieval. See the [KVMem documentation](docs/kvmem.md) for the FastLLM integration.
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer) for attention, MLA, and related operators. The optional MiMo/Naive SM120 MXFP4 EP backend directly uses its [SM120 CuTeDSL MegaMoE](https://github.com/flashinfer-ai/flashinfer/tree/main/flashinfer/moe_ep/kernel_src/sm120/split_cutedsl_megakernel) (Apache-2.0). FastLLM supplies same-process symmetric storage, weight adaptation, and native CUDA graph replay. This backend ships precompiled CUBINs. Native C++/CUDA owns weight repacking, P2P workspaces, and full-model graphs; inference does not depend on FlashInfer, PyTorch, Triton, CuTeDSL, or cuda-python. Those packages are build-time tools for regenerating the kernel package. The bundled specialization is SM120/110 SMs, EP4/EP8, H4096/I2048/E256/top-k8; other model dimensions or EP configurations require regenerated artifacts. See the [provenance notice](third_party/flashinfer_sm120_ep/NOTICE.txt) and [capacity, chunking, and build instructions](tools/mega_moe_sm120/USAGE.txt). The existing SM90 FP8 backend remains built in.
- [TurboMind / LMDeploy GEMM kernels](https://github.com/InternLM/lmdeploy/tree/main/src/turbomind/kernels/gemm): the SM70 s884 (`SM70_MMA_884` / HMMA 8x8x4) core bundled under `third_party/turbomind` is ported from this source and is used for AWQ INT4, block-scaled FP8, and NVFP4 Linear paths.
- [1Cat-vLLM's SM70 TurboMind integration](https://github.com/1CatAI/1Cat-vLLM/tree/main/csrc/sm70_turbomind) for the AWQ integration and the FP8/NVFP4 type, layout, and small-batch tactic references. FastLLM separately implements its Torch-free raw-pointer bridge, model-weight format conversion, unaligned padding, fallbacks, and dispatch.
- [1Cat-vLLM v1.6.1 SM70 kernels](https://github.com/1CatAI/1Cat-vLLM/tree/v1.6.1/csrc/sm70_turbomind/ops) (Apache-2.0) informed the fused HyperMix schedule, MoE route grouping, and Volta matrix tiling for Qwen4 on V100. FastLLM uses its own tensor layouts, peer communication interfaces, and CUDA Graph scheduling.
- [KTransformers](https://github.com/kvcache-ai/ktransformers/blob/main/csrc/ktransformers_ext/cpu_backend/backend.cpp) for dynamic MoE thread scheduling; see also the [design article](https://zhuanlan.zhihu.com/p/1900318746402329329).
- [Lvllm](https://github.com/guqiong96/Lvllm/blob/main/csrc/lk/moe.cpp) for NUMA-aware MoE scheduling.
- [FreeToken](https://github.com/FlashML-org/FreeToken) for design ideas behind CUDA expert caching and related hybrid inference optimizations, including GPU-side routing and LRU cache management, on-demand refills of expert weights from host memory, and CUDA Graph-compatible execution. See the [CUDA expert cache documentation](docs/cuda-expert-cache.md) for implementation and extension details.
- [vLLM](https://github.com/vllm-project/vllm/tree/main/vllm/entrypoints/openai/tool_parsers) for tool-call parsing.
- [json11](https://github.com/dropbox/json11) for JSON construction and parsing.

Thank you to every open-source contributor. If an attribution is missing, please report it through an Issue.

</details>
