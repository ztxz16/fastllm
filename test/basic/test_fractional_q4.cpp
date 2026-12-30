// Check both permutations against original safetensors codes, independently
// of CUDA. Include complete and partial MMA panels in the device regression.
#include "weights/fractional_q4_source.h"
#include "weights/int8_perchannel_source.h"
#include "devices/cpu/fractional_q4.h"
#if defined(USE_CUDA) && !defined(USE_ROCM)
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-norm.h"
#include "devices/cuda/fastllm-cuda-w8a8.h"
#include <cuda_runtime.h>
#endif
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>

using namespace fastllm;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("fractional_q4 mismatch");
}

static void checkRoundTrip(Data &w) {
    std::vector<uint8_t> bytes(w.GetFastllmFormateBytes());
    check(bytes.size() == 2 * sizeof(int) + w.GetBytes());
    w.ExportFastllmFormat(bytes.data());
    Data restored(FLOAT32, w.dims);
    restored.CreateFromFastllmFormat(bytes.data(), bytes.size());
    check(w.dataType == restored.dataType && w.GetBytes() == restored.GetBytes());
    check(!memcmp(w.cpuData, restored.cpuData, w.GetBytes()));
    if (w.dataType == NVFP4_BLOCK_16_E4M3_PACKED)
        check(restored.blockK == 1 && restored.blockM == 16);
}

static void run(bool cuda, bool draft, int k = 4096) {
    const int n = 32, groups = k / 256;
    std::mt19937 gen(127);
    std::vector<uint8_t> codes(n * k / 2);
    std::vector<uint16_t> scales(n * groups), offsets(n * groups);
    for (auto &v : codes) v = uint8_t(gen());
    for (int i = 0; i < n * groups; ++i) {
        scales[i] = float_to_half((i % 7 + 1) / 256.f);
        offsets[i] = float_to_half(-7.5f + (i % 5) / 8.f);
    }
    const auto path = std::filesystem::temp_directory_path() /
        ("ft-fractional-" + std::to_string(std::random_device{}()) + ".bin");
    FractionalQ4Source src;
    src.groups = groups;
    src.type = draft ? FRACTIONAL_Q4_BF16 : FRACTIONAL_Q4;
    {
        std::ofstream file(path, std::ios::binary);
        auto write = [&](const auto &values) {
            TensorFileRange part{path.string(), uint64_t(file.tellp()), values.size() * sizeof(values[0])};
            file.write(reinterpret_cast<const char *>(values.data()), part.bytes);
            check(bool(file));
            return part;
        };
        src.codes = write(codes);
        src.scales = write(scales);
        src.offsets = write(offsets);
    }
    Data w(src.type, {n, k});
    w.Allocate(false);
    check(w.GetBytes() == size_t(n * groups * 132));
    std::unique_ptr<uint8_t[]> packed(src.Read(src.type));
    std::filesystem::remove(path);
    memcpy(w.cpuData, packed.get(), w.GetBytes());
    checkRoundTrip(w);
    for (int i = 0; i < n * groups; ++i) {
        fractional::Group g(w, i / groups, i % groups);
        check(g.scale == half_to_float(scales[i]) && g.offset == half_to_float(offsets[i]));
        for (int j = 0; j < 256; ++j)
            check(g.code(j) == ((codes[i * 128 + j / 2] >> ((j % 2) * 4)) & 15));
    }
    for (int rows : {1, 7, 9, 23, 65}) {
        Data x(BFLOAT16, {rows, k}), y(BFLOAT16, {rows, n}), bias;
        x.Allocate(false);
        for (int i = 0; i < rows * k; ++i)
            fractional::write(x, i, float(int(gen() % 255) - 127) / 128);
        FractionalQ4LinearCPU(x, w, bias, y);
        for (int r = 0; r < rows; ++r) {
            double dot = 0;
            for (int j = 0; j < k; ++j) {
                int value = (codes[j / 2] >> (4 * (j % 2))) & 15;
                dot += fractional::value(x, r * k + j) * (value + half_to_float(offsets[j / 256])) *
                       half_to_float(scales[j / 256]);
            }
            check(std::abs(dot - fractional::value(y, r * n)) < .005 * (1 + std::abs(dot)));
        }
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (cuda) {
            Data out(BFLOAT16, {rows, n});
            x.ToDevice(CUDA, std::vector<int>{0});
            w.ToDevice(CUDA, std::vector<int>{0});
            out.ToDevice(CUDA, std::vector<int>{0});
            out.Allocate(false);
            if (!FastllmCudaFractionalQ4Linear(x, w, out))
                throw std::runtime_error("fractional_q4 dispatch failed");
            out.ToDevice(CPU);
            w.ToDevice(CPU);
            for (int i = 0; i < rows * n; ++i) {
                float ref = fractional::value(y, i);
                float got = fractional::value(out, i);
                if (!(std::abs(got - ref) < .009f * (1 + std::abs(ref)))) {
                    fprintf(stderr, "draft=%d rows=%d i=%d ref=%f got=%f\n", draft, rows, i, ref, got);
                    throw std::runtime_error("fractional_q4 projection mismatch");
                }
            }
        }
#endif
    }
}

static void checkPerChannel(bool cuda, int k) {
    struct Item {
        std::string fileName, dtype;
        std::vector<int> intShape;
        std::vector<uint64_t> data_offsets;
        uint64_t bytes;
        std::shared_ptr<TensorSource> source;
    };
    const int n = 67;
    std::string error;
    auto quant = json11::Json::parse(R"({"format":"int-quantized","config_groups":{"g":{
        "weights":{"num_bits":8,"type":"int","strategy":"channel","dynamic":false,"symmetric":true},
        "input_activations":{"num_bits":8,"type":"int","strategy":"token","dynamic":true,"symmetric":true}
    }}})", error);
    check(error.empty());
    std::mt19937 gen(120);
    std::vector<int8_t> codes(n * k);
    std::vector<uint16_t> scales(n);
    for (auto &v : codes) v = int8_t(gen());
    std::fill_n(codes.begin(), k, -128);
    std::fill_n(codes.begin() + k, k, 127);
    for (int c = 0; c < n; ++c) scales[c] = Float32ToBFloat16RNEBits((c % 3 + 1) / 256.f);
    const auto path = std::filesystem::temp_directory_path() /
        ("ft-w8-" + std::to_string(std::random_device{}()) + ".bin");
    const std::string name = "model.language_model.layers.0.mlp.up_proj.weight";
    std::map<std::string, Item> tensors;
    tensors[name] = {path.string(), "I8", {n, k}, {0}, codes.size()};
    auto missing = tensors;
    bool rejected = false;
    try { NormalizeInt8PerChannelSources(quant, missing); }
    catch (const std::invalid_argument &) { rejected = true; }
    check(rejected);
    tensors[name + "_scale"] = {path.string(), "BF16", {n, 1}, {codes.size()}, n * 2};
    NormalizeInt8PerChannelSources(quant, tensors);
    check(tensors.size() == 1 && tensors[name].source && tensors[name].source->StoredType() == INT8_PERCHANNEL);
    {
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char *>(codes.data()), codes.size());
        file.write(reinterpret_cast<const char *>(scales.data()), scales.size() * 2);
        check(bool(file));
    }
    std::unique_ptr<uint8_t[]> packed(tensors[name].source->Read(INT8_PERCHANNEL));
    std::filesystem::remove(path);
    Data w(INT8_PERCHANNEL, {n, k});
    w.Allocate(false);
    check(w.GetBytes() == size_t(n) * (k + 8) && w.GetBytes() == tensors[name].bytes);
    memcpy(w.cpuData, packed.get(), w.GetBytes());
    checkRoundTrip(w);
    for (int rows : {1, 4, 5, 13, 32}) {
        Data x(BFLOAT16, {rows, k}), y(BFLOAT16, {rows, n}), bias;
        x.Allocate(false);
        if (rows % 2 == 0) {
            bias.Resize({n});
            bias.Allocate(false);
            for (int c = 0; c < n; ++c) fractional::write(bias, c, c * .125f);
        }
        // Exact multiples of the per-token scale provide an independent oracle.
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < k; ++j) {
                int v = j == 0 || r == 0 ? 127 : int(gen() % 255) - 127;
                fractional::write(x, size_t(r) * k + j, r == 1 ? 0.f : v * (1 << (r % 4)) / 128.f);
            }
        }
        Int8PerChannelLinearCPU(x, w, bias, y);
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < n; ++c) {
                double dot = 0;
                for (int j = 0; j < k; ++j)
                    dot += fractional::value(x, size_t(r) * k + j) * codes[c * k + j];
                float ref = float(dot * BFloat16BitsToFloat32(scales[c]) + (rows % 2 ? 0. : c * .125));
                check(reinterpret_cast<const uint16_t *>(y.cpuData)[r * n + c] == Float32ToBFloat16RNEBits(ref));
            }
        }
#if defined(USE_CUDA) && !defined(USE_ROCM)
        if (cuda) {
            Data out(BFLOAT16, {rows, n});
            for (auto *t : {&x, &w, &out, &bias})
                if (!t->dims.empty()) t->ToDevice(CUDA, std::vector<int>{0});
            out.Allocate(false);
            check(FastllmCudaInt8PerChannelLinear(x, w, bias, out));
            out.ToDevice(CPU);
            w.ToDevice(CPU);
            if (memcmp(y.cpuData, out.cpuData, y.GetBytes()))
                throw std::runtime_error("W8A8 projection mismatch");
        }
#endif
    }
}

static void checkCache() {
    Data values(BFLOAT16, {4, 32});
    values.Allocate(false);
    for (int i = 0; i < 32; ++i) {
        fractional::write(values, i, i < 2 ? (i == 0 ? -7 : 8) : i % 2 ? 1.5f : 2.5f);
        fractional::write(values, i + 32, 0.f);
        fractional::write(values, i + 64, -3.f);
        fractional::write(values, i + 96, float(i % 16) * .125f);
    }
    fractional::roundCache(values);
    for (int i = 0; i < 32; ++i) {
        // Ties round on the unsigned integer code, before adding the offset.
        check(fractional::value(values, i) == (i < 2 ? (i == 0 ? -7 : 8) : i % 2 ? 1 : 3));
        check(fractional::value(values, i + 32) == 0);
        check(fractional::value(values, i + 64) == -3);
        check(fractional::value(values, i + 96) == float(i % 16) * .125f);
    }
}

static void checkVision(bool affine) {
    const auto path = std::filesystem::temp_directory_path() /
        ("ft-vision-" + std::to_string(std::random_device{}()) + ".bin");
    VisionGroup32Source source;
    const int step = affine ? 16 : 32;
    {
        std::ofstream file(path, std::ios::binary);
        const uint16_t scales[] = {float_to_half(.25f), float_to_half(.125f)};
        const uint16_t minima[] = {float_to_half(-1.5f), float_to_half(-.25f)};
        for (int j = 0; j < 2 * step; ++j) file.put(char(0x5e + j));
        file.write(reinterpret_cast<const char *>(scales), 4);
        if (affine) file.write(reinterpret_cast<const char *>(minima), 4);
        check(bool(file));
        source.codes = {path.string(), 0, uint64_t(step * 2)};
        source.scales = {path.string(), uint64_t(step * 2), 4};
        if (affine) source.minima = {path.string(), uint64_t(step * 2 + 4), 4};
    }
    std::unique_ptr<uint8_t[]> raw(source.Read(FLOAT16));
    std::filesystem::remove(path);
    const auto *values = reinterpret_cast<const uint16_t *>(raw.get());
    for (int i = 0; i < 64; ++i) {
        int q = affine ? ((0x5e + i / 2) >> (4 * (i % 2))) & 15 : int(int8_t(0x5e + i));
        float ref = q * (i < 32 ? .25f : .125f);
        if (affine) ref -= i < 32 ? 1.5f : .25f;
        check(half_to_float(values[i]) == ref);
    }
}

#if defined(USE_CUDA) && !defined(USE_ROCM)
static void checkPagedCache() {
    // Compare all writes to non-contiguous slots against CPU quantization
    // applied to the original unrounded global-layer K and V.
    constexpr int tokens = 3, dim = 128, stride = 4 * dim;
    Data packed(BFLOAT16, {tokens, stride}), norm(FLOAT32, {dim});
    Data pages(INT32, {tokens}), offsets(INT32, {tokens}), slots(INT32, {tokens});
    Data q(BFLOAT16, {tokens, dim}), k(BFLOAT16, {tokens, dim}), v(BFLOAT16, {tokens, dim});
    const int physical[tokens] = {5, 0, 3};
    for (Data *x : {&packed, &norm, &pages, &offsets, &slots}) x->Allocate(false);
    for (int i = 0; i < tokens * stride; ++i)
        fractional::write(packed, i, (int(i * 23 % 89) - 45) / 32.f);
    std::fill_n((float *)norm.cpuData, dim, 1.f);
    for (int i = 0; i < tokens; ++i) {
        ((int *)pages.cpuData)[i] = physical[i] / 2;
        ((int *)offsets.cpuData)[i] = physical[i] % 2;
        ((int *)slots.cpuData)[i] = physical[i];
    }
    for (Data *x : {&packed, &norm, &pages, &offsets, &slots, &q, &k, &v}) {
        x->ToDevice(CUDA, std::vector<int>{0});
        x->Allocate(false);
    }
    FastllmCudaMusePrefillQkv(packed.cudaData, nullptr, norm.cudaData, norm.cudaData, q.cudaData,
                             k.cudaData, v.cudaData, tokens, 1, 1, 0, 1.e-5f, 1.f, 1.f, nullptr, stride);
    k.ToDevice(CPU);
    v.ToDevice(CPU);
    fractional::roundCache(k);
    fractional::roundCache(v);
    for (bool decode : {false, true}) {
        Data kc(BFLOAT16, {6, dim}), vc(BFLOAT16, {6, dim});
        for (Data *x : {&kc, &vc}) {
            x->ToDevice(CUDA, std::vector<int>{0});
            x->Allocate(false);
            check(cudaMemset(x->cudaData, 0, x->GetBytes()) == cudaSuccess);
        }
        FastllmMuseDecodeSlots meta;
        if (decode) meta = {static_cast<const int *>(offsets.cudaData), 2, 3};
        FastllmCudaMusePrefillQkv(packed.cudaData, nullptr, norm.cudaData, norm.cudaData, q.cudaData,
            kc.cudaData, vc.cudaData, tokens, 1, 1, 0, 1.e-5f, 1.f, 1.f, nullptr, stride,
            static_cast<const int *>(decode ? pages.cudaData : slots.cudaData), true, meta);
        kc.ToDevice(CPU);
        vc.ToDevice(CPU);
        for (int i = 0; i < tokens * dim; ++i) {
            int pos = physical[i / dim] * dim + i % dim;
            check(fractional::value(kc, pos) == fractional::value(k, i));
            check(fractional::value(vc, pos) == fractional::value(v, i));
        }
        for (int row : {1, 2, 4})
            for (int j = row * dim; j < (row + 1) * dim; ++j)
                check(!fractional::value(kc, j) && !fractional::value(vc, j));
    }
}

static void checkGatedQueryLayout() {
    if (FastllmCudaRuntimeArch() < 89) return;
    constexpr int batch = 3, heads = 16, dim = 128, stride = (2 * heads + 2) * dim;
    for (int tokens : {1, batch}) {
        Data norm(BFLOAT16, {batch * heads, dim}), packed(BFLOAT16, {batch, stride});
        Data key(BFLOAT16, {batch, 128, dim}), value(BFLOAT16, {batch, 128, dim});
        Data pages(INT32, {batch + 1}), ids(INT32, {batch}), lengths(INT32, {batch});
        Data out(BFLOAT16, {batch, heads * dim}), scratch(INT8);
        for (Data *x : {&norm, &packed, &key, &value, &pages, &ids, &lengths, &out}) {
            x->Allocate(false);
            std::memset(x->cpuData, 0, x->GetBytes());
        }
        for (int b = 0; b < batch; ++b) {
            ((int *)pages.cpuData)[b + 1] = b + 1;
            ((int *)ids.cpuData)[b] = batch - b - 1;
            ((int *)lengths.cpuData)[b] = 2;
            for (int j = 0; j < dim; ++j) {
                int offset = (batch - b - 1) * 128 * dim + j;
                for (int t = 0; t < 2; ++t) {
                    fractional::write(key, offset + t * dim, t ? -1.f : 1.f);
                    fractional::write(value, offset + t * dim, (t ? -1.f : 1.f) * (b + 1));
                }
                for (int h = 0; h < heads; ++h) {
                    int row = tokens == 1 ? b * heads + h : h * batch + b;
                    fractional::write(norm, row * dim + j, ((h + b) % 3) ? 2.f : -2.f);
                }
            }
        }
        for (Data *x : {&norm, &packed, &key, &value, &pages, &ids, &lengths, &out})
            x->ToDevice(CUDA, std::vector<int>{0});
        // Raw Q and the gate are both zero. Using raw Q would average the
        // opposite values to zero. Normalized Q selects one of them.
        check(FastllmCudaMusePagedAttentionGated(scratch, norm.cudaData, tokens, nullptr, batch,
            packed.cudaData, key.cudaData, value.cudaData, (const int *)pages.cudaData,
            (const int *)ids.cudaData, (const int *)lengths.cudaData, out.cudaData,
            nullptr, nullptr, batch, 1, stride, (heads + 2) * dim, 128, -1,
            1.f / std::sqrt(float(dim)), false));
        out.ToDevice(CPU);
        for (int b = 0; b < batch; ++b)
            for (int h = 0; h < heads; ++h)
                for (int j = 0; j < dim; ++j)
                    check(fractional::value(out, (b * heads + h) * dim + j) ==
                          (((h + b) % 3) ? .5f : -.5f) * (b + 1));
    }
}

static void checkGatedVerification() {
    if (FastllmCudaRuntimeArch() < 89) return;
    // Two requests with two and three tentative rows. The first crosses
    // a page boundary. Its two pages are physically after the second.
    constexpr int rows = 5, heads = 16, dim = 128, stride = (2 * heads + 2) * dim;
    Data q(BFLOAT16, {heads, rows, dim}), packed(BFLOAT16, {rows, stride});
    Data k(BFLOAT16, {3, 128, dim}), v(BFLOAT16, {3, 128, dim});
    Data pages(INT32, {3}), ids(INT32, {3}), lengths(INT32, {2}), queries(INT32, {3}), scratch(INT8);
    auto inputs = {&q, &packed, &k, &v, &pages, &ids, &lengths, &queries};
    for (auto *x : inputs) {
        x->Allocate(false);
        std::memset(x->cpuData, 0, x->GetBytes());
    }
    int prefix[] = {0, 2, 3}, order[] = {1, 2, 0}, last[] = {1, 3}, offsets[] = {0, 2, 5};
    std::memcpy(pages.cpuData, prefix, sizeof(prefix));
    std::memcpy(ids.cpuData, order, sizeof(order));
    std::memcpy(lengths.cpuData, last, sizeof(last));
    std::memcpy(queries.cpuData, offsets, sizeof(offsets));
    for (int i = 0; i < dim; ++i) {
        fractional::write(v, 255 * dim + i, 2.f);
        fractional::write(v, 256 * dim + i, 4.f);
        for (int t = 0; t < 3; ++t)
            fractional::write(v, t * dim + i, -2.f * (t + 1));
    }
    for (auto *x : inputs) x->ToDevice(CUDA, std::vector<int>{0});
    // Reuse the split workspace and change the visibility on each call.
    for (int window : {-1, 1, 0, -1}) {
        Data out(BFLOAT16, {rows, heads * dim});
        out.ToDevice(CUDA, std::vector<int>{0});
        out.Allocate(false);
        check(FastllmCudaMusePagedAttentionGated(scratch, q.cudaData, rows, (const int *)queries.cudaData, 2,
            packed.cudaData, k.cudaData, v.cudaData, (const int *)pages.cudaData,
            (const int *)ids.cudaData, (const int *)lengths.cudaData, out.cudaData,
            nullptr, nullptr, rows, 1, stride, (heads + 2) * dim, 128, window,
            1.f / std::sqrt(float(dim)), false));
        out.ToDevice(CPU);
        for (int row = 0; row < rows; ++row) {
            int end = row < 2 ? 128 + row : row - 1;
            int start = window < 0 ? 0 : std::max(0, end - 1 - window);
            float expected = 0;
            for (int t = start; t < end; ++t)
                expected += row < 2 ? std::max(0, t - 126) : -t - 1;
            expected /= end - start;
            for (int j = 0; j < heads * dim; ++j)
                check(std::abs(fractional::value(out, row * heads * dim + j) - expected) < 0.0002f);
        }
    }
}

static void checkCompactPanelTail() {
    // Full output stride must survive a short final panel and a cached plan.
    constexpr int width = 6656, cols = 4368, rows = 32, pitch = 4 + (width / 16) * 9;
    Data w(NVFP4_BLOCK_16_E4M3_PACKED, {cols, width}), bias;
    w.blockK = 1;
    w.blockM = 16;
    w.isModelWeight = true;
    w.Allocate(false);
    for (int c = 0; c < cols; ++c) {
        auto *row = w.cpuData + c * pitch;
        const float scale = float(1 + c % 7);
        memcpy(row, &scale, sizeof(scale));
        // E4M3 0x38 = 1 and E2M1 0x2 = 1.
        memset(row + 4, 0x22, pitch - 4);
        for (int j = 12; j < pitch; j += 9) row[j] = 0x38;
    }
    Data x(BFLOAT16, {rows, width}), y(BFLOAT16, {rows, cols});
    x.Allocate(false);
    memset(x.cpuData, 0, x.GetBytes());
    for (int r = 0; r < rows; ++r) fractional::write(x, r * width + r, float(r + 1));
    w.ToDevice(CUDA, std::vector<int>{0});
    x.ToDevice(CUDA, std::vector<int>{0});
    for (int i = 0; i < 2; ++i) {
        y.ToDevice(CUDA, std::vector<int>{0});
        y.Allocate(false);
        check(FastllmCudaBFloat16MatMulNVFP4Block16(x, w, bias, y, rows, width, cols));
        y.ToDevice(CPU);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c)
                check(fractional::value(y, r * cols + c) == (r + 1) * (1 + c % 7));
    }
}

static void checkCompactProjection() {
    constexpr int width = 6656, cols = 32, pitch = 4 + (width / 16) * 9;
    Data w(NVFP4_BLOCK_16_E4M3_PACKED, {cols, width}), bias;
    w.blockK = 1;
    w.blockM = 16;
    w.Allocate(false);
    check(w.GetBytes() == cols * pitch);
    std::mt19937 gen(713);
    std::vector<float> weights(cols * width);
    const float values[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    for (int c = 0; c < cols; ++c) {
        auto *row = w.cpuData + c * pitch;
        const float global = (1 + c % 4) * .0001f;
        memcpy(row, &global, sizeof(global));
        for (int block = 0; block < width / 16; ++block) {
            auto *p = row + 4 + block * 9;
            const int code = p[8] = gen() % 127;
            const float scale = code < 8 ? code / 512.f : std::ldexp(1.f + (code & 7) / 8.f, code / 8 - 7);
            for (int j = 0; j < 8; ++j) p[j] = gen() & 255;
            for (int j = 0; j < 16; ++j) {
                int q = (p[j / 2] >> (4 * (j & 1))) & 15;
                weights[c * width + block * 16 + j] = values[q & 7] * (q & 8 ? -scale : scale) * global;
            }
        }
    }
    checkRoundTrip(w);
    std::vector<uint8_t> original(w.cpuData, w.cpuData + w.GetBytes());
    w.isModelWeight = true;
    w.ToDevice(CUDA, std::vector<int>{0});
    void *address = w.cudaData;
    // DFlash projects a complete merged matrix and then borrows its KV rows.
    // A projection must not leave that owner in a tiled representation.
    {
        w.name = "dflash.layers.0.self_attn.mergeqkv.weight";
        Data x(BFLOAT16, {1, width}), y(BFLOAT16, {1, cols}), view;
        x.Allocate(false);
        memset(x.cpuData, 0, x.GetBytes());
        x.ToDevice(CUDA, std::vector<int>{0});
        y.ToDevice(CUDA, std::vector<int>{0});
        y.Allocate(false);
        check(FastllmCudaBFloat16MatMulNVFP4Block16(x, w, bias, y, 1, width, cols));
        check(!w.cudaNativeNvfp4Layout && !w.IsRepacked && w.cudaData == address);
        view.FakeFrom(w, 16 * pitch);
        check(view.cudaData == static_cast<uint8_t *>(address) + 16 * pitch);
        w.name = "model.layers.0.self_attn.mergeqkv.weight";
    }
    const bool bf16Prefill = FastllmCudaRuntimeArch() >= 80;
    for (int rows : {1, 2, 7, 8, 9, 16, 17, 31, 32, 65, 1}) {
        Data x(BFLOAT16, {rows, width}), y(BFLOAT16, {rows, cols});
        x.Allocate(false);
        for (int i = 0; i < rows * width; ++i)
            fractional::write(x, i, float(int(gen() % 255) - 127) / 128);
        std::vector<double> ref(rows * cols);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c)
                for (int k = 0; k < width; ++k) {
                    float value = weights[c * width + k];
                    // cuBLAS prefill consumes the scaled panel rounded to BF16.
                    if (rows >= 32 && bf16Prefill)
                        value = BFloat16BitsToFloat32(Float32ToBFloat16RNEBits(value));
                    ref[r * cols + c] += fractional::value(x, r * width + k) * value;
                }
        x.ToDevice(CUDA, std::vector<int>{0});
        y.ToDevice(CUDA, std::vector<int>{0});
        y.Allocate(false);
        check(FastllmCudaBFloat16MatMulNVFP4Block16(x, w, bias, y, rows, width, cols));
        check(w.cudaData == address && w.GetBytes() == original.size());
#if CUDART_VERSION >= 12080 && !defined(CUDA_NO_TENSOR_CORE)
        if (FastllmCudaRuntimeArch() == 120) check(w.cudaNativeNvfp4Layout && w.IsRepacked);
#endif
        if (rows == 7 && w.cudaNativeNvfp4Layout) {
            Data clone;
            clone.CopyFrom(w);
            clone.ToDevice(CPU);
            check(!clone.cudaNativeNvfp4Layout && !clone.IsRepacked);
            check(clone.GetBytes() == original.size() && !memcmp(clone.cpuData, original.data(), original.size()));
        }
        y.ToDevice(CPU);
        for (int i = 0; i < rows * cols; ++i)
            check(std::abs(fractional::value(y, i) - ref[i]) < .005 * (1 + std::abs(ref[i])));
    }
    w.ToDevice(CPU);
    check(!w.cudaNativeNvfp4Layout && !w.IsRepacked);
    check(!memcmp(w.cpuData, original.data(), original.size()));
    checkRoundTrip(w);
}
#endif

int main(int argc, char **) {
    const bool cuda = argc > 1;
#if defined(USE_CUDA) && !defined(USE_ROCM)
    int devices = 0;
    if (cuda && (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1 || FastllmCudaRuntimeArch() < 70))
        return 77;
    if (cuda) { checkPagedCache(); checkGatedQueryLayout(); checkGatedVerification(); checkCompactProjection(); checkCompactPanelTail(); }
#endif
    checkPerChannel(cuda, 256);
    checkPerChannel(cuda, 6656);
    checkCache();
    checkVision(true);
    checkVision(false);
    run(cuda, false);
    run(cuda, false, 2048); // TP2 attention output shard
    run(cuda, false, 9984); // TP2 down projection (39 groups)
    run(cuda, true);
    puts("PASS");
}
