# MAGI-2 NVFP4 视频生成

支持文本生成带音轨的视频和以单张图片为首帧生成视频。需要 MAGI-2 NVFP4 的完整目录，包括文本编码器、分词器、DiT、VAE 和音频权重。原始文件约 310 GiB，建议放在本地 SSD。输出为 H.264 视频和双声道 AAC 音频。

## 构建

使用仓库的 Linux x86 打包脚本时，`./make_whl.sh --magi2` 会将生成和服务程序、后端库及许可文件放入 wheel。`--all-backends` 也包含此后端。普通构建保持可选，安装后可用 `ftllm magi2 --help` 检查命令行。

该后端默认关闭。需要 Linux、C++17、CUDA 12 或以上、SM80 或以上的 NVIDIA GPU、OpenSSL 开发包和支持 libx264、AAC 的 FFmpeg。原生推理无需 PyTorch。示例使用 SM120，其他设备替换 `CUDA_ARCH`。

```bash
cmake -S . -B build -DUSE_CUDA=ON -DCUDA_ARCH=120 -DBUILD_MAGI2=ON \
  -DCMAKE_BUILD_TYPE=Release -DUNIT_TEST=ON
cmake --build build --target fastllm_tools magi2_generate magi2_server -j 8
export PYTHONPATH="$PWD/build/tools:$PYTHONPATH"
export PATH="$PWD/build/src/models/magi2:$PATH"
export MODEL=/data/models/MAGI-2-NVFP4
```

## 生成与内存规划

```bash
python -m ftllm.cli magi2 --model "$MODEL" --cpu-heads auto \
  --prompt "日落时湖面上的一只小船" --width 512 --height 288 \
  --seconds 1.6 --fps 12.5 --steps 16 --output lake.mp4
```

可直接调用 `magi2_generate`，参数与 `ftllm magi2` 相同。指定 `--image first.png` 使用首帧。`--device 0` 表示当前可见设备中的第一张卡。

- 默认使用完整注意力，专家权重按需解为 BF16。`--video-keep 20` 只保留部分视频 KV 块，并额外保留局部块、音频和文本。此时还可显式开启 `--sage-attention`。这两项均会影响数值和画质。
- 单卡可用 `--cpu-heads auto` 根据计算与传输耗时选择专家分配，或指定 0 至 16。CPU 计算需要支持 AVX-512 BF16 的处理器及带 OpenMP 的 GCC 12 或以上版本。`--cpu-heads 0` 由 GPU 计算全部专家，仍可能从主存搬运权重。
- 内存紧张时用 `--stream-weights --ssd-cache auto --cpu-heads 0` 按路由读取。`--ssd-cache 0` 关闭应用层专家缓存。慢盘会增加每一步耗时。缓存预算不含系统页缓存、传输缓冲和 CPU 专家权重。
- 多卡可使用 `--expert-gpus 4`。卡数须整除 16。选择多卡前检查可见设备顺序和卡间访问能力。

## HTTP 服务

```bash
python -m ftllm.cli server "$MODEL" --devices 0 --output ./videos \
  --host 127.0.0.1 --port 8080
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/videos -H 'Content-Type: application/json' \
  -d '{"prompt":"A boat on a blue lake","size":"512x288","seconds":1.6,"num_inference_steps":16}'
```

轮询 `GET /v1/videos/{id}`，完成后从 `GET /v1/videos/{id}/content` 下载。首帧请求用 multipart 的 `first_frame` 字段。绑定非回环地址时需要认证，可直接运行 `magi2_server --api-key-file FILE`。状态检查只验证模型索引和服务进程，完整生成还需要足够的 GPU、内存、磁盘空间和 FFmpeg。

## 验证

```bash
cmake --build build --target magi2_options magi2_kernels magi2_placement -j 8
ctest --test-dir build -R magi2 --output-on-failure
magi2_kernels "$MODEL"
magi2_placement "$MODEL" 1 4 --stream-weights
```
