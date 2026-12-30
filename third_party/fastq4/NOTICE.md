# 代码来源

fastq4 基于 FastLLM 的 Qwen4-Exp 实现。对应工作区本地基线为 `78c2c0b`，提取时的上游为 `4627e89`。最终同步到 `487a589`，新增的 Mistral Nano 变更未涉及本项目。根目录保留 FastLLM 原有 [Apache 2.0 许可证](LICENSE)。

本项目裁剪了模型注册、前端及构建目标，调整了权重加载、专家打包、CUDA 工作区、采样、前缀检查点和内存管理。保留了通用计算后端与 Qwen4 所需的模型执行代码。带有其他架构名称的共享文件或辅助函数不代表提供其他模型的入口。

随项目保留原始版权声明与许可文件，包括 CUTLASS、FlashInfer、Basalt、TurboMind、GGUF、json11、stb 相关源码和 `third_party` 目录下的许可证与引用说明。模型、词表、CUDA Toolkit、NCCL 以及系统动态库由部署环境提供。
