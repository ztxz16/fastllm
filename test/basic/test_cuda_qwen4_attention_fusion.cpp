#include "fastllm.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "models/qwen4_kvmem.h"
#include <numeric>
#include "devices/cuda/fastllm-cuda.cuh"
#include "utils/utils.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace fastllm;

static void Require(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

static void Init(Data &data, const std::vector<int> &shape, int seed) {
    data.Resize(shape);
    data.Allocate();
    for (uint64_t i = 0; i < data.Count(0); ++i) {
        float value = std::sin((i + seed) * 1.137f) * 2.3f;
        if (data.dataType == FLOAT32) ((float*)data.cpuData)[i] = value;
        else if (data.dataType == FLOAT16) ((uint16_t*)data.cpuData)[i] = float_to_half(value);
        else {
            uint32_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            ((uint16_t*)data.cpuData)[i] = bits >> 16;
        }
    }
    data.ToDevice(DataDevice::CUDA, {0}, true);
}

static void Cache(Data &data, int heads, int capacity, int length, int dim) {
    data.Expansion({heads, capacity, dim});
    data.Resize({heads, length, dim});
    std::memset(data.cpuData, 0x35, data.expansionBytes);
    data.ToDevice(DataDevice::CUDA, {0}, true);
}

static std::vector<unsigned char> Read(const Data &data, bool capacity = false) {
    std::vector<unsigned char> bytes(capacity ? data.expansionBytes : data.GetBytes());
    Require(cudaMemcpy(bytes.data(), data.cudaData, bytes.size(), cudaMemcpyDeviceToHost) == cudaSuccess,
            "CUDA copy failed");
    return bytes;
}

static void Equal(const Data &a, const Data &b, const char *name, bool capacity = false) {
    const auto av = Read(a, capacity), bv = Read(b, capacity);
    if (av == bv) return;
    size_t mismatches = 0;
    float maxError = 0;
    bool close = a.dataType == FLOAT32;
    const int unit = a.dataType == FLOAT32 ? 4 : 2;
    for (size_t i = 0; i < av.size(); i += unit) {
        if (std::memcmp(av.data() + i, bv.data() + i, unit) == 0) continue;
        ++mismatches;
        auto number = [&](const unsigned char *p) {
            float x;
            if (unit == 4) std::memcpy(&x, p, 4);
            else {
                uint16_t h; std::memcpy(&h, p, 2);
                if (a.dataType == FLOAT16) x = half_to_float(h);
                else { uint32_t u = (uint32_t)h << 16; std::memcpy(&x, &u, 4); }
            }
            return x;
        };
        const float actual = number(av.data() + i), expected = number(bv.data() + i);
        const float error = std::abs(actual - expected);
        maxError = std::max(maxError, error);
        close = close && std::isfinite(actual) && std::isfinite(expected) &&
                error <= 2e-6f + 2e-6f * std::abs(expected);
    }
    if (close) return;
    std::fprintf(stderr, "%s: %zu differing elements, max error %.9g\n", name, mismatches, maxError);
    throw std::runtime_error("fused attention differs from separate operators");
}

static void Run(DataType type, int batch, int sequence, int dim, bool mrope, int rotaryWidth = 0) {
    const int qHeads = 6, kvHeads = 2, previous = 11;
    const int rotary = rotaryWidth ? rotaryWidth : dim / 2, sectionH = rotary / 8, sectionW = rotary / 8;
    Data qgate(type), key(type), value(type), qnorm(FLOAT32), knorm(FLOAT32), positions(FLOAT32);
    Init(qgate, {batch, sequence, qHeads * dim * 2}, 1);
    Init(key, {batch, sequence, kvHeads * dim}, 7);
    Init(value, key.dims, 13);
    Init(qnorm, {dim}, 17); Init(knorm, {dim}, 23);
    std::vector<float> pos((mrope ? 3 : batch) * sequence);
    for (size_t i = 0; i < pos.size(); ++i) pos[i] = 100003 + i * 7;
    positions.CopyFrom(Data(FLOAT32, {mrope ? 3 : batch, sequence}, pos));
    positions.ToDevice(DataDevice::CUDA, {0}, true);
    Data kc(type), vc(type), rk(type), rv(type), q(type), gate(type), rq(type), rg(type);
    Cache(kc, batch * kvHeads, previous + sequence + 17, previous, dim);
    Cache(vc, batch * kvHeads, previous + sequence + 31, previous, dim);
    Cache(rk, batch * kvHeads, previous + sequence + 17, previous, dim);
    Cache(rv, batch * kvHeads, previous + sequence + 31, previous, dim);
    std::shared_ptr<Qwen4KvMem> tiered;
    Data tk(type), tv(type), tq(type), tg(type);
    if (dim % 8 == 0) {
        KvMemConfig cfg;
        cfg.enabled = true; cfg.maxTokens = previous + sequence + 32; cfg.residentTokens = 4;
        tiered = std::make_shared<Qwen4KvMem>(cfg, type, batch * kvHeads, dim, 0);
        tiered->Attach(tk, tv, tiered);
        Require(FastllmCudaQwen4KVAppend(kc, vc, 0, tk, tv), "tiered prefix append");
        tk.Resize(kc.dims); tv.Resize(vc.dims);
    }
    auto fused = [&](int offset) {
        Require(FastllmCudaQwen4AttentionPrepare(qgate, key, value, qnorm, knorm,
            positions, q, gate, kc, vc, dim, rotary, sectionH, sectionW,
            1e-6f, 1000000.f, offset), "fused preparation rejected");
    };
    auto reference = [&](int offset) {
        Data split(type), nk(type), nv(type);
        // Only metadata changes; restore it before the fused call.
        qgate.Reshape({batch, sequence, qHeads, 2 * dim});
        Split(qgate, -1, 0, dim, split);
        Split(qgate, -1, dim, 2 * dim, rg);
        qgate.Reshape({batch, sequence, qHeads * dim * 2});
        rg.Reshape({batch, sequence, qHeads * dim});
        RMSNorm(split, qnorm, 1e-6f, rq);
        key.Reshape({batch, sequence, kvHeads, dim});
        RMSNorm(key, knorm, 1e-6f, nk);
        key.Reshape({batch, sequence, kvHeads * dim});
        nv.CopyFrom(value); nv.Reshape({batch, sequence, kvHeads, dim});
        if (mrope) {
            Qwen35InterleavedRope(rq, positions, rotary,
                rotary / 2 - sectionH - sectionW, sectionH, sectionW, 1000000.f, 1.f);
            Qwen35InterleavedRope(nk, positions, rotary,
                rotary / 2 - sectionH - sectionW, sectionH, sectionW, 1000000.f, 1.f);
        } else {
            RopeEncoding(rq, positions, rotary, 1000000.f, 1.f, true);
            RopeEncoding(nk, positions, rotary, 1000000.f, 1.f, true);
        }
        PermuteSelf(rq, {0, 2, 1, 3}); rq.Reshape({batch * qHeads, sequence, dim});
        PermuteSelf(nk, {0, 2, 1, 3}); nk.Reshape({batch * kvHeads, sequence, dim});
        PermuteSelf(nv, {0, 2, 1, 3}); nv.Reshape({batch * kvHeads, sequence, dim});
        Require(FastllmCudaQwen4KVAppend(nk, nv, offset, rk, rv), "reference append rejected");
    };
    for (int offset : {previous, previous - 3}) {
        reference(offset);
        const auto oldK = Read(kc, true), oldV = Read(vc, true);
        fused(offset);
        if (tiered) {
            Require(FastllmCudaQwen4AttentionPrepare(qgate, key, value, qnorm, knorm,
                positions, tq, tg, tk, tv, dim, rotary, sectionH, sectionW,
                1e-6f, 1000000.f, offset), "tiered fused append");
            Equal(q, tq, "tiered Q"); Equal(gate, tg, "tiered gate");
            const int length = offset + sequence;
            Data indices(INT32, {1, length}); indices.Allocate();
            std::iota((int *)indices.cpuData, (int *)indices.cpuData + length, 0);
            indices.ToDevice(DataDevice::CUDA, {0}, true);
            Data ak(type, {batch * kvHeads, length, dim}), av(type, ak.dims),
                 bk(type, ak.dims), bv(type, ak.dims);
            for (auto *x : {&ak, &av, &bk, &bv}) { x->ToDevice(DataDevice::CUDA, {0}, false); x->Allocate(false); }
            for (auto *x : {&kc, &vc, &tk, &tv}) x->Resize({batch * kvHeads, length, dim});
            Require(FastllmCudaQwen4GatherKV(kc, vc, indices, ak, av), "reference gather");
            Require(FastllmCudaQwen4GatherKV(tk, tv, indices, bk, bv), "tiered gather");
            Equal(ak, bk, "tiered K"); Equal(av, bv, "tiered V");
            kc.Resize({batch * kvHeads, previous, dim}); vc.Resize(kc.dims);
        }
        Equal(q, rq, "Q"); Equal(gate, rg, "gate");
        // Compare the entire allocation to also check untouched prefix/tail.
        Equal(kc, rk, "K cache", true); Equal(vc, rv, "V cache", true);
        auto untouched = [&](const Data &cache, const std::vector<unsigned char> &old) {
            const auto now = Read(cache, true);
            const int unit = type == FLOAT32 ? 4 : 2;
            for (int h = 0; h < batch * kvHeads; ++h) {
                for (int token = 0; token < cache.expansionDims[1]; ++token) {
                    if (token >= offset && token < offset + sequence) continue;
                    const auto index = (h * cache.strides[0] + token * dim) * unit;
                    Require(std::memcmp(now.data() + index, old.data() + index, dim * unit) == 0,
                            "fused preparation changed cache outside append interval");
                }
            }
        };
        untouched(kc, oldK); untouched(vc, oldV);
    }
    Data context(type), fusedOut(type), referenceOut(type);
    Init(context, {batch * qHeads, sequence, dim}, 31);
    Require(FastllmCudaQwen4AttentionOutput(context, gate, fusedOut), "fused output rejected");
    referenceOut.CopyFrom(context);
    PermuteSelf(referenceOut, {1, 0, 2});
    referenceOut.Reshape({sequence, batch, -1});
    PermuteSelf(referenceOut, {1, 0, 2});
    SigmoidMulTo(referenceOut, gate);
    Equal(fusedOut, referenceOut, "output gate");

    const auto before = Read(kc, true);
    Require(!FastllmCudaQwen4AttentionPrepare(qgate, key, value, qnorm, knorm,
        positions, q, gate, kc, vc, dim, rotary, sectionH, sectionW,
        1e-6f, 1000000.f, previous + sequence + 17), "invalid capacity accepted");
    Require(before == Read(kc, true), "fallback modified cache");

    std::printf("dtype=%d batch=%d seq=%d dim=%d mrope=%d %s PASS\n",
                (int)type, batch, sequence, dim, mrope,
                type == FLOAT32 ? "FP32_TOLERANCE" : "EXACT");
}

static void CheckPackedOutputGate() {
    constexpr int batch = 2, rows = 33, heads = 3, dim = 256;
    Data packed(FLOAT16), gate(FLOAT16), context(FLOAT16), expected(FLOAT16), actual(FLOAT16);
    Init(packed, {batch, rows, heads, 2 * dim}, 1);
    Init(context, {batch * heads, rows, dim}, 31);
    Split(packed, -1, dim, 2 * dim, gate);
    gate.Reshape({batch, rows, heads * dim});
    packed.Reshape({batch, rows, 2 * heads * dim});
    Require(FastllmCudaQwen4AttentionOutput(context, gate, expected), "contiguous gate rejected");
    Require(FastllmCudaQwen4AttentionOutput(context, packed, actual), "packed gate rejected");
    Require(actual.dims == expected.dims && Read(actual) == Read(expected), "packed output gate differs");
    std::puts("PASS packed output gate");
}

static void CheckPrefillIndexCompression() {
    constexpr int rows = 133, groups = rows / 4, dim = 128;
    Data keys(FLOAT32), positions(FLOAT32), norm(FLOAT32), actual(FLOAT32);
    Init(keys, {rows, dim}, 13);
    Init(norm, {dim}, 41);
    std::vector<float> pos(rows);
    std::iota(pos.begin(), pos.end(), 131072.f);
    positions.CopyFrom(Data(FLOAT32, {rows}, pos));
    positions.ToDevice(CUDA, {0});
    Require(FastllmCudaQwen4CompressPrefillGroups(keys, positions, norm, 4, 64, 1e-6f, 1e7f, actual),
            "prefill index compression rejected");
    Data complete, pooled, averaged, reference, posGroups, first;
    Split(keys, 0, 0, groups * 4, complete);
    complete.Reshape({groups, 4, dim});
    Split(complete, 1, 0, 1, pooled);
    pooled.Reshape({groups, dim});
    for (int member = 1; member < 4; ++member) {
        Data part;
        Split(complete, 1, member, member + 1, part);
        part.Reshape({groups, dim});
        AddTo(pooled, part);
    }
    Mul(pooled, .25f, averaged);
    RMSNorm(averaged, norm, 1e-6f, reference);
    Split(positions, 0, 0, groups * 4, posGroups);
    posGroups.Reshape({groups, 4});
    Split(posGroups, 1, 0, 1, first);
    first.Reshape({1, groups});
    reference.Reshape({1, groups, 1, dim});
    RopeEncoding(reference, first, 64, 1e7f, 1.f, true);
    reference.Reshape({groups, dim});
    Require(actual.dims == reference.dims && Read(actual) == Read(reference), "prefill compressed keys differ");
}

#ifndef USE_ROCM
// A one-ULP change in RoPE can change the indexer's selected KV pages.
static void CheckPackedIndexer() {
    constexpr int rows = 3, heads = 2, width = 128;
    Data input(FLOAT16, {1, rows, (heads + 1) * width}), reference(FLOAT16, {1, rows, heads, width});
    Data norm(FLOAT32, {width}), positions(FLOAT32, {1, rows}, {162.f, 215.f, 350.f});
    Data query, key;
    input.Allocate(); reference.Allocate(); norm.Allocate();
    auto *packed = reinterpret_cast<uint16_t *>(input.cpuData);
    auto *ref = reinterpret_cast<uint16_t *>(reference.cpuData);
    auto *weight = reinterpret_cast<float *>(norm.cpuData);
    std::fill_n(packed, input.Count(0), float_to_half(1.f));
    std::fill_n(ref, reference.Count(0), float_to_half(1.f));
    std::fill_n(weight, width, 1.f);
    weight[5] = half_to_float(15515); weight[37] = half_to_float(47332);
    weight[10] = half_to_float(13822); weight[42] = half_to_float(49215);
    weight[24] = half_to_float(16440); weight[56] = half_to_float(14626);
    for (int row = 0; row < rows; ++row)
        std::fill_n(packed + ((heads + 1) * row + heads) * width, width, float_to_half(float(row + 2)));
    for (auto *tensor : {&input, &reference, &norm, &positions}) tensor->ToDevice(CUDA, {0}, true);
    Require(qwen4::TryPrepareIndexer(input, norm, positions, heads, width, 64, 1e-6f, 1e7f, query, key),
            "packed prefill indexer declined");
    FastllmCudaRMSNorm(reference, norm, reference, 1e-6f);
    FastllmCudaRopeEncoding(reference, positions, 64, 1e7f, 1.f, true);
    Require(Read(query) == Read(reference), "packed indexer changed rounded query");
    key.ToDevice(CPU);
    for (int row = 0; row < rows; ++row)
        for (int col = 0; col < width; ++col)
            Require(reinterpret_cast<uint16_t *>(key.cpuData)[row * width + col] == float_to_half(float(row + 2)),
                    "packed indexer changed raw key");
}
#endif

int main() {
    try {
        if (FastllmCudaGetDeviceCount() < 1) return 77;
        FastllmCudaSetDevice(0); SetThreads(2);
        CheckPackedOutputGate();
#ifndef USE_ROCM
        CheckPackedIndexer();
#endif
        CheckPrefillIndexCompression();
        Run(FLOAT16, 2, 129, 256, false, 64);
        Run(FLOAT16, 1, 129, 256, true, 64);
        for (auto type : {FLOAT16, BFLOAT16, FLOAT32}) {
            for (int dim : {32, 64, 96, 128, 192, 256, 384, 508}) {
                for (int seq : {1, 2, 5, 9, 17})
                    Run(type, 1, seq, dim, false);
            }
            Run(type, 2, 5, 256, false);
            Run(type, 1, 5, 256, true);
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what()); return 1;
    }
    return 0;
}
