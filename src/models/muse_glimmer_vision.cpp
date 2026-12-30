#include "muse_glimmer.h"
#include "executor.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#ifdef USE_CUDA
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-vision.h"
#endif

namespace fastllm {
namespace {
    struct VisionScope {
        void *previous = GetExecutor();
#ifdef USE_CUDA
        int previousDevice = FastllmCudaGetDeviceCount() > 0 ? FastllmCudaGetDevice() : -1;
#endif
        ~VisionScope() {
            SetCurrentThreadExecutor(previous);
#ifdef USE_CUDA
            if (previousDevice >= 0) FastllmCudaSetDevice(previousDevice);
#endif
        }
    };

    // Each frame is packed in window order once. Global layers attend over
    // that entire sequence, local layers use contiguous window ranges.
    struct Span {
        int start, length;
        Data x, y, angles;
        Span(int start, int n, const std::vector<float> &px, const std::vector<float> &py)
            : start(start), length(n),
              x(FLOAT32, {1, n}, std::vector<float>(px.begin() + start, px.begin() + start + n)),
              y(FLOAT32, {1, n}, std::vector<float>(py.begin() + start, py.begin() + start + n)) {}
    };

    void RunAttention(Data &packed, Span &span, int heads, int dim, Data &out) {
        const int n = span.length, width = heads * dim;
        Data qkv;
        qkv.FakeFrom(packed, (size_t)span.start * 3 * width * packed.unitSize);
        qkv.Resize({1, n, 3 * width});
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (packed.dataDevice == DataDevice::CUDA) {
            AssertInFastLLM(FastllmCudaVisionAttention(qkv, span.x, span.y, span.angles, 1, heads, dim, out),
                            "Muse Glimmer CUDA vision attention failed.");
            return;
        }
#endif
        // CPU uses float activations. Rotate the two axes and transpose
        // directly into [head, patch, channel] for bidirectional attention.
        Data q(FLOAT32, {heads, n, dim}), k(FLOAT32, q.dims), v(FLOAT32, q.dims);
        for (Data *part : {&q, &k, &v}) part->Allocate();
        int half = dim / 2, quarter = dim / 4;
        if (span.angles.dims.empty()) {
            span.angles.Resize({n, dim});
            span.angles.Allocate();
            auto *table = (float *)span.angles.cpuData;
            for (int i = 0; i < n; ++i) {
                for (int d = 0; d < half; ++d) {
                    float pos = ((float *)(d < quarter ? span.x : span.y).cpuData)[i];
                    float a = pos / std::pow(10000.f, (float)(d % quarter) / quarter);
                    table[i * dim + d] = std::cos(a);
                    table[i * dim + half + d] = std::sin(a);
                }
            }
        }
        for (int i = 0; i < n; ++i) {
            auto *cs = (float *)span.angles.cpuData + i * dim;
            for (int h = 0; h < heads; ++h) {
                auto *src = (float *)qkv.cpuData + i * 3 * width + h * dim;
                int off = (h * n + i) * dim;
                for (Data *part : {&q, &k}) {
                    auto *dst = (float *)part->cpuData + off;
                    for (int d = 0; d < half; ++d) {
                        dst[d] = src[d] * cs[d] - src[d + half] * cs[d + half];
                        dst[d + half] = src[d + half] * cs[d] + src[d] * cs[d + half];
                    }
                    src += width;
                }
                memcpy((float *)v.cpuData + off, src, dim * sizeof(float));
            }
        }
        Data result;
        Attention(q, k, v, *GetEmptyData(), result, 1, 1.0f / std::sqrt((float)dim), 2);
        Permute(result, {1, 0, 2}, out);
        out.Reshape({1, n, width});
    }

    // Bilinear interpolation with half-pixel centers and zero padding.
    void Interpolate(const float *table, int side, int width, int index, int rows, int cols, float *out) {
        const float y = (index / cols + 0.5f) * side / rows - 0.5f;
        const float x = (index % cols + 0.5f) * side / cols - 0.5f;
        const int top = (int)std::floor(y), left = (int)std::floor(x);
        std::fill(out, out + width, 0.0f);
        for (int r = top; r <= top + 1; ++r) {
            for (int c = left; c <= left + 1; ++c) {
                if (r < 0 || c < 0 || c >= side || r >= side) continue;
                float coeff = (1.f - std::abs(y - r)) * (1.f - std::abs(x - c));
                const float *entry = table + (r * side + c) * width;
                for (int j = 0; j < width; ++j) out[j] += entry[j] * coeff;
            }
        }
    }
}

void MuseGlimmerModel::EncodeVision(const std::vector<Data *> &frames, int device, Data &features) {
    AssertInFastLLM(!frames.empty() && !windowedVision.empty(), "Missing Muse Glimmer vision inputs or weights.");
    int count = 0;
    for (auto *frame : frames) {
        AssertInFastLLM(frame && frame->dataType == INT8 && frame->cpuData && frame->dims.size() == 3 &&
                        frame->dims[0] > 0 && frame->dims[1] > 0 && !(frame->dims[0] % 2) &&
                        !(frame->dims[1] % 2) && frame->dims[2] == patchWidth,
                        "Invalid Muse Glimmer patch grid.");
        count += frame->dims[0] * frame->dims[1] / 4;
    }
    VisionScope scope;
    if (visionDevice == -2) {
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (device == -2 && CanUseGPUForward()) {
            auto free = FastllmCudaGetFreeSizes();
            int id = threadTpPreparedDevices.empty() ? FastllmCudaGetDevice() : threadTpPreparedDevices.front();
            if (id >= 0 && id < (int)free.size() && free[id] > (6LL << 30)) device = id;
        }
        AssertInFastLLM(device < FastllmCudaGetDeviceCount(), "Invalid Muse Glimmer vision GPU.");
#else
        AssertInFastLLM(device < 0, "This build does not support CUDA vision.");
#endif
        visionDevice = std::max(-1, device);
    }
    const bool gpu = visionDevice >= 0;
    static thread_local Executor exec(true);
    exec.SetFirstDevice(gpu ? "cuda:" + std::to_string(visionDevice) : "cpu");
    SetCurrentThreadExecutor(&exec);
#ifdef USE_CUDA
    if (gpu) FastllmCudaSetDevice(visionDevice);
#endif
    const int width = visionWidth, heads = visionHeads, dim = width / heads;
    const std::string tower = "model.vision_tower.";
    auto W = [&](const std::string &key) -> Data & { return weight.weight.at(key); };
    auto norm = [&](Data &in, const std::string &p, Data &out) {
        exec.Run("LayerNorm", {{"input", &in}, {"gamma", &W(p + ".weight")},
                 {"beta", &W(p + ".bias")}, {"output", &out}}, {{"eps", visionEps}}, {{"axis", -1}});
    };
    auto linear = [&](Data &in, const std::string &p, Data &out) {
        Linear(in, W(p + ".weight"), W(p + ".bias"), out);
    };
    auto &table = W(tower + "patch_embedder.position_embedding_table.weight");
    table.ToDevice(DataDevice::CPU);
    AssertInFastLLM(table.dataType == FLOAT32 && table.dims == std::vector<int>({visionSide * visionSide, width}),
                    "Invalid Muse Glimmer position table.");
    features.dataType = FLOAT32;
    features.Resize({count, embed_dim});
    features.Allocate();
    auto &patchWeight = W(tower + "patch_embedder.patch_embedding.weight");
    const int columns = patchWeight.dims.back();
    const bool mergedPatch = columns * 2 == patchWidth;
    AssertInFastLLM(columns == patchWidth || mergedPatch, "Invalid Muse temporal embedding width.");
    int offset = 0;
    for (Data *frame : frames) {
        const int h = frame->dims[0], w = frame->dims[1], n = h * w;
        Data patches(FLOAT32, {1, n, columns}), positions(FLOAT32, {1, n, width});
        patches.Allocate();
        positions.Allocate();
        std::vector<float> x(n), y(n);
        std::vector<int> order(n);
        std::vector<std::unique_ptr<Span>> windows;
        int row = 0;
        for (int top = 0; top < h; top += visionSide) {
            for (int left = 0; left < w; left += visionSide) {
                int start = row;
                for (int r = top; r < std::min(h, top + visionSide); ++r) {
                    for (int c = left; c < std::min(w, left + visionSide); ++c, ++row) {
                        int index = r * w + c;
                        order[index] = row;
                        x[row] = c + 1;
                        y[row] = r + 1;
                        auto *dst = (float *)patches.cpuData + row * columns;
                        auto *src = frame->cpuData + index * patchWidth;
                        AssertInFastLLM(!mergedPatch || !std::memcmp(src, src + columns, columns),
                                        "Image-only Muse projector cannot encode distinct video frames.");
                        for (int j = 0; j < columns; ++j) dst[j] = src[j] * (2.f / 255.f) - 1.f;
                        // Muse 1.5 uses row-major IJ positions. Earlier
                        // checkpoints interpolate over the transposed grid.
                        Interpolate((float *)table.cpuData, visionSide, width, index,
                                    ijPositions ? h : w, ijPositions ? w : h,
                                    (float *)positions.cpuData + row * width);
                    }
                }
                windows.emplace_back(new Span(start, row - start, x, y));
            }
        }
        Span global(0, n, x, y);
        if (gpu) {
            ToDataType(patches, FLOAT16);
            ToDataType(positions, FLOAT16);
        }
        Data projected, hidden;
        Linear(patches, patchWeight, *GetEmptyData(), projected);
        AddTo(projected, positions);
        norm(projected, tower + "ln_pre", hidden);
        patches.FreeSpace();
        positions.FreeSpace();
        projected.FreeSpace();
        for (int i = 0; i < (int)windowedVision.size(); ++i) {
            const auto p = tower + "layers." + std::to_string(i);
            Data normalized, packed, attention, residual;
            norm(hidden, p + ".norm1", normalized);
            linear(normalized, p + ".attn.qkv", packed);
            if (!windowedVision[i] || windows.size() == 1) {
                RunAttention(packed, global, heads, dim, attention);
            } else {
                attention.dataType = hidden.dataType;
                attention.Resize(hidden.dims);
                attention.ToDevice(hidden.dataDevice, hidden.dataDeviceIds, false);
                attention.Allocate();
                for (auto &window : windows) {
                    Data part;
                    RunAttention(packed, *window, heads, dim, part);
                    size_t pos = (size_t)window->start * width * part.unitSize;
                    size_t bytes = (size_t)window->length * width * part.unitSize;
#ifdef USE_CUDA
                    if (gpu) FastllmCudaCopyFromDeviceToDevice((uint8_t *)attention.cudaData + pos, part.cudaData, bytes);
                    else
#endif
                        memcpy(attention.cpuData + pos, part.cpuData, bytes);
                }
            }
            packed.FreeSpace();
            linear(attention, p + ".attn.proj", residual);
            AddTo(hidden, residual);
            // The feed-forward layer is independent across patches.
            for (int start = 0; start < n; start += 1024) {
                Data rows, input, intermediate, output;
                rows.FakeFrom(hidden, (size_t)start * width * hidden.unitSize);
                rows.Resize({1, std::min(1024, n - start), width});
                norm(rows, p + ".norm2", input);
                linear(input, p + ".mlp.fc1", intermediate);
                Gelu(intermediate, intermediate);
                linear(intermediate, p + ".mlp.fc2", output);
                AddTo(rows, output);
            }
        }
        Data post;
        norm(hidden, tower + "ln_post", post);
        post.ToDevice(DataDevice::CPU);
        // Restore raster order and fold each 2x2 neighborhood channel first.
        Data merged(post.dataType, {n / 4, width * 4});
        merged.Allocate();
        auto shuffle = [&](auto *source, auto *target) {
            for (int i = 0; i < n; ++i) {
                int r = i / w, c = i % w;
                auto *dst = target + (r / 2 * (w / 2) + c / 2) * width * 4 + (r % 2) * 2 + c % 2;
                for (int j = 0; j < width; ++j) dst[4 * j] = source[order[i] * width + j];
            }
        };
        if (gpu) shuffle((uint16_t *)post.cpuData, (uint16_t *)merged.cpuData);
        else shuffle((float *)post.cpuData, (float *)merged.cpuData);
        Data first, second, output;
        Linear(merged, W("model.vision_adapter.fc1.weight"), *GetEmptyData(), first);
        Gelu(first, first);
        Linear(first, W("model.vision_adapter.fc2.weight"), *GetEmptyData(), second);
        Gelu(second, second);
        Linear(second, W("model.vision_projection.weight"), *GetEmptyData(), output);
        output.ToDevice(DataDevice::CPU);
        ToDataTypeForceCPU(output, FLOAT32);
        AssertInFastLLM(output.Count(0) == (size_t)(n / 4) * embed_dim, "Invalid Muse Glimmer feature width.");
        memcpy((float *)features.cpuData + (size_t)offset * embed_dim, output.cpuData, output.Count(0) * sizeof(float));
        offset += n / 4;
    }
}
}
