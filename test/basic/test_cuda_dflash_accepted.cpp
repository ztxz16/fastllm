#include "fastllm.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-dflash-graph.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace fastllm;

static void require(bool valid, const char *message) {
    if (!valid) throw std::runtime_error(message);
}

static void upload(Data &data, const void *src, size_t bytes) {
    data.dataDevice = DataDevice::CUDA;
    data.dataDeviceIds = {0};
    data.Allocate(false);
    FastllmCudaCopyFromHostToDevice(data.cudaData, const_cast<void *>(src), bytes);
}

static std::vector<uint16_t> read16(const Data &data, size_t count) {
    std::vector<uint16_t> host(count);
    FastllmCudaCopyFromDeviceToHost(host.data(), data.cudaData, count * sizeof(uint16_t));
    return host;
}

static void checkHalfShardGather(int columns, int offset, int padding) {
    const int rows = 1 + 65535 / columns, count = rows * columns;
    const int stride = offset + columns + padding;
    std::vector<uint16_t> bits(count);
    for (int i = 0; i < count; ++i) bits[i] = uint16_t(i);
    std::vector<float> expected(count), actual(rows * stride, 12345.5f);
    Data source(FLOAT16, {count}), reference(FLOAT32, {count}), packed(FLOAT32, {rows, stride});
    upload(source, bits.data(), count * sizeof(uint16_t));
    upload(reference, expected.data(), count * sizeof(float));
    upload(packed, actual.data(), actual.size() * sizeof(float));
    require(FastllmHalfToFloat(source.cudaData, reference.cudaData, count), "reference FP16 promotion failed");
    FastllmCudaDFlashGatherHalfShard(source.cudaData, static_cast<float *>(packed.cudaData) + offset,
                                    rows, columns, stride);
    ForceDeviceSync();
    FastllmCudaCopyFromDeviceToHost(expected.data(), reference.cudaData, count * sizeof(float));
    FastllmCudaCopyFromDeviceToHost(actual.data(), packed.cudaData, actual.size() * sizeof(float));
    for (int r = 0; r < rows; ++r) {
        const float *row = actual.data() + r * stride;
        require(std::memcmp(row + offset, expected.data() + r * columns, columns * sizeof(float)) == 0,
                "gather changed FP16 promotion");
        for (int c = 0; c < stride; ++c)
            if (c < offset || c >= offset + columns) require(row[c] == 12345.5f, "gather overwrote adjacent shard");
    }
}

static void checkPeerReduction() {
    if (FastllmCudaGetDeviceCount() < 2 || FastllmCudaRuntimeArch() < 80 ||
        !FastllmCudaPeerAccessInit({0, 1})) return;
    constexpr int count = 513 * 8; // Also exercise a partial last CTA.
    std::vector<float> a(count), b(count);
    for (int i = 0; i < count; ++i) {
        a[i] = float(i % 197 - 83) / 13;
        b[i] = float(i % 269 - 97) / 57;
    }
    Data local(FLOAT16, {count}, a), peer(FLOAT16, {count}, b), staged(FLOAT16, {count}, b);
    peer.ToDevice(DataDevice::CUDA, {1}, true);
    FastllmCudaSetDevice(1);
    ForceDeviceSync();
    FastllmCudaSetDevice(0);
    local.ToDevice(DataDevice::CUDA, {0}, true);
    staged.ToDevice(DataDevice::CUDA, {0}, true);
    Data actual(BFLOAT16, {count}), expected(BFLOAT16, {count});
    actual.ToDevice(DataDevice::CUDA, {0}, true); actual.Allocate(false);
    expected.ToDevice(DataDevice::CUDA, {0}, true); expected.Allocate(false);
    require(FastllmCudaDFlashReducePeer(local, peer, actual), "peer reduction not launched");
    require(FastllmCudaAddTo(local, staged, 1.0f) &&
            FastllmHalfToBF16(local.cudaData, expected.cudaData, count), "reference reduction failed");
    require(read16(actual, count) == read16(expected, count), "peer FP16 sum to BF16 differs");
}

static void checkMultiRankPeerSum() {
    std::vector<int> devices;
    for (int i = 0; i < std::min(4, FastllmCudaGetDeviceCount()); ++i) devices.push_back(i);
    if (devices.size() < 2 || !FastllmCudaPeerAccessInit(devices)) return;
    constexpr int count = 1031;
    std::vector<Data> inputs(devices.size()), rootInputs(devices.size());
    std::vector<const Data *> parts;
    for (int device : devices) {
        std::vector<float> values(count);
        for (int i = 0; i < count; ++i)
            values[i] = float((i * (device + 3) + 13) % 137 - 64) / (7 + device);
        Data host(BFLOAT16, {count}, values);
        inputs[device].CopyFrom(host);
        rootInputs[device].CopyFrom(host);
        inputs[device].ToDevice(DataDevice::CUDA, {device}, true);
        FastllmCudaSetDevice(device);
        ForceDeviceSync();
        FastllmCudaSetDevice(0);
        rootInputs[device].ToDevice(DataDevice::CUDA, {0}, true);
        parts.push_back(&inputs[device]);
    }
    Data actual(BFLOAT16, {count});
    actual.ToDevice(DataDevice::CUDA, {0}, false);
    actual.Allocate(false);
    require(FastllmCudaDFlashSumPeers(parts, actual), "peer sum unavailable");
    for (size_t i = 1; i < parts.size(); ++i)
        require(FastllmCudaAddTo(rootInputs[0], rootInputs[i], 1.f), "reference add failed");
    actual.ToDevice(DataDevice::CPU);
    rootInputs[0].ToDevice(DataDevice::CPU);
    require(std::memcmp(actual.cpuData, rootInputs[0].cpuData, actual.GetBytes()) == 0,
            "multi-rank sum changed the BF16 rounding order");
}

static void checkCandidateMerge(int ranks, int k) {
    constexpr int rows = 7, first = 1, count = 5;
    const int plane = rows * k;
    std::vector<int> packed(2 * ranks * plane);
    std::vector<float> expected;
    for (int row = 0; row < rows; ++row) {
        std::vector<std::pair<float,int>> candidates;
        for (int rank = 0; rank < ranks; ++rank) {
            for (int i = 0; i < k; ++i) {
                const int id = rank * k + (k - 1 - i);
                const int index = rank * 2 * plane + row * k + i;
                const float score = row == first ? -std::numeric_limits<float>::infinity()
                                                 : float((row + i) % 3);
                packed[index] = id;
                std::memcpy(&packed[index + plane], &score, sizeof(score));
                if (score >= -1.e30f) candidates.emplace_back(-score, id);
            }
        }
        if (row < first || row >= first + count) continue;
        std::sort(candidates.begin(), candidates.end());
        candidates.resize(k, {1.e30f, std::numeric_limits<int>::max()});
        for (auto candidate : candidates) {
            expected.push_back(float(candidate.second));
            expected.push_back(-candidate.first);
        }
    }
    Data input(INT32, {int(packed.size())}), output(FLOAT32, {count, 2 * k});
    upload(input, packed.data(), packed.size() * sizeof(int));
    std::vector<float> result(expected.size());
    upload(output, result.data(), result.size() * sizeof(float));
    require(FastllmCudaDFlashMergeTopK(input, output, ranks, rows, first, count, k), "candidate merge failed");
    FastllmCudaCopyFromDeviceToHost(result.data(), output.cudaData, result.size() * sizeof(float));
    require(result == expected, "candidate merge changed score ordering, tied IDs or padding");
}

static void checkDeviceProposals(int vocab, float topP) {
    constexpr int batch = 3, drafts = 2, k = 2;
    constexpr int rows = batch * (drafts + 1);
    std::vector<float> logits(rows * vocab, -100.f), temperatures(rows, 1.f), topPs(rows, topP);
    std::vector<int> topK(rows, 1), tokens(batch * drafts), ids(batch * drafts * k);
    std::vector<float> probabilities(ids.size(), 0.f);
    for (int b = 0; b < batch; ++b) {
        for (int t = 0; t <= drafts; ++t) {
            int id = 5 + b * (drafts + 1) + t;
            logits[(b * (drafts + 1) + t) * vocab + id] = 100.f;
            if (t == drafts) continue;
            int i = b * drafts + t;
            tokens[i] = id + (t == b ? 100 : 0);
            ids[i*k] = tokens[i];
            probabilities[i*k] = 1.f;
        }
    }
    Data target(FLOAT32, {rows, vocab}), dt(INT32, {batch, drafts});
    Data dc(INT32, {batch * drafts, k}), dp(FLOAT32, {batch * drafts, k});
    upload(target, logits.data(), logits.size() * sizeof(float));
    upload(dt, tokens.data(), tokens.size() * sizeof(int));
    upload(dc, ids.data(), ids.size() * sizeof(int));
    upload(dp, probabilities.data(), probabilities.size() * sizeof(float));
    auto sample = [&](bool device, std::vector<int> &counts, bool consume = false) {
        std::vector<int> out(rows);
        auto *scores = static_cast<float *>(target.cudaData);
        const int *proposal = device ? static_cast<int *>(dt.cudaData) : tokens.data();
        const int *candidates = device ? static_cast<int *>(dc.cudaData) : ids.data();
        const float *q = device ? static_cast<float *>(dp.cudaData) : probabilities.data();
        bool ok = consume ? FastllmCudaDFlashSampleProposal(
            scores, temperatures.data(), topK.data(), topPs.data(), proposal, candidates, q,
            out.data(), counts.data(), batch, drafts, k, vocab, device, true) :
            FastllmCudaDFlashRejectionSamplingWithProposal(
            scores, temperatures.data(), topK.data(), topPs.data(), proposal, candidates, q,
            out.data(), counts.data(), batch, drafts, k, vocab, device);
        require(ok, "rejection sampling failed");
        return out;
    };
    std::vector<int> host(batch), gpu(batch);
    auto reference = sample(false, host);
    require(sample(true, gpu) == reference && gpu == host && gpu == std::vector<int>({0,1,2}),
            "batched device proposals changed rejection results");
    std::vector<float> preserved(logits.size());
    FastllmCudaCopyFromDeviceToHost(preserved.data(), target.cudaData, preserved.size() * sizeof(float));
    require(preserved == logits, "read-only rejection sampling modified logits");
    require(sample(true, gpu, true) == reference && gpu == host, "in-place logits changed rejection results");
    upload(target, logits.data(), logits.size() * sizeof(float));
    ids[(drafts * k) + 1] = vocab;
    upload(dc, ids.data(), ids.size() * sizeof(int));
    sample(true, gpu);
    require(gpu[0] == 0 && gpu[1] < 0 && gpu[2] == 2, "invalid candidate attributed to the wrong request");
}

int main() {
    if (FastllmCudaGetDeviceCount() == 0) return 77;
    FastllmCudaSetDevice(0);
    checkHalfShardGather(1024, 8, 0);
    checkHalfShardGather(1027, 1, 3);
    checkPeerReduction();
    checkMultiRankPeerSum();
    checkDeviceProposals(1024, 1.f);
    checkDeviceProposals(65536, .95f); // Multi-CTA in-place softmax and top-p scratch reuse.
    for (int ranks : {1, 2, 3, 4}) for (int k : {1, 7, 16, 17, 32, 50}) checkCandidateMerge(ranks, k);
    const int lens[] = {1, 4, 8}, past[] = {2, 11, 7}, positions[] = {2, 4094, 1000000};
    constexpr int requests = 3, features = 3, width = 31, layers = 5, heads = 2, dim = 128;
    constexpr int columns = layers * 2 * heads * dim;
    std::vector<FastllmDFlashAcceptedRow> rows;
    for (int b = 0; b < requests; ++b)
        for (int t = 0; t < lens[b]; ++t) rows.push_back({b * 8 + t, b, t, positions[b] + t});
    const int tokens = rows.size();
    std::vector<Data> hidden(features);
    std::vector<const void*> ptrs;
    for (int f = 0; f < features; ++f) {
        std::vector<float> values(requests * 8 * width);
        for (size_t i = 0; i < values.size(); ++i) values[i] = float(int(i % 53) - 20 + f) / 16;
        hidden[f].CopyFrom(Data(FLOAT16, {1, requests * 8, width}, values));
        hidden[f].ToDevice(DataDevice::CUDA, {0}, true);
        ptrs.push_back(hidden[f].cudaData);
    }
    size_t rowBytes = tokens * sizeof(rows[0]);
    std::vector<uint8_t> packed(rowBytes + ptrs.size() * sizeof(void*));
    memcpy(packed.data(), rows.data(), rowBytes);
    memcpy(packed.data() + rowBytes, ptrs.data(), ptrs.size() * sizeof(void*));
    Data packet(INT8, {int(packed.size())});
    upload(packet, packed.data(), packed.size());
    auto *map = static_cast<const FastllmDFlashAcceptedRow*>(packet.cudaData);
    Data combined(BFLOAT16, {1, tokens, features * width});
    combined.dataDevice = DataDevice::CUDA;
    combined.dataDeviceIds = {0};
    combined.Allocate(false);
    FastllmCudaDFlashGatherAccepted(map, combined.cudaData, tokens, features, width, true, false);
    auto got = read16(combined, combined.Count(0));
    for (int r = 0; r < tokens; ++r) for (int f = 0; f < features; ++f) for (int c = 0; c < width; ++c) {
        float ref = float((rows[r].source * width + c) % 53 - 20 + f) / 16;
        uint32_t bits; memcpy(&bits, &ref, sizeof(bits));
        require(got[(r * features + f) * width + c] == bits >> 16, "incorrect accepted feature row");
    }
    std::vector<float> values(tokens * columns), normValues(layers * dim), frequencies(dim / 2);
    for (size_t i = 0; i < values.size(); ++i) values[i] = float(int(i % 73) - 30) / 32;
    for (size_t i = 0; i < normValues.size(); ++i) normValues[i] = 0.5f + (i % 9) / 16.f;
    for (size_t i = 0; i < frequencies.size(); ++i) frequencies[i] = 1.f / (1 + i);
    Data kv(BFLOAT16, {1, tokens, columns}, values), norm(FLOAT32, {layers, dim}, normValues);
    Data inv(FLOAT32, {dim/2}, frequencies);
    for (auto *d : {&kv, &norm, &inv}) d->ToDevice(DataDevice::CUDA, {0}, true);
    std::vector<Data> batchCaches(requests * layers * 2), serialCaches(batchCaches.size());
    std::vector<FastllmDFlashKvView> views;
    int base = 0;
    for (int b = 0; b < requests; ++b) {
        std::vector<Data*> serial;
        for (int j = 0; j < layers * 2; ++j) {
            int capacity = past[b] + lens[b] + 3;
            size_t index = b * layers * 2 + j;
            for (Data *d : {&batchCaches[index], &serialCaches[index]}) {
                d->dataType = FLOAT16;
                d->UpdateUnitSize();
                d->Expansion({heads, capacity, dim});
                d->Resize({heads, past[b], dim});
                std::fill_n(reinterpret_cast<uint16_t*>(d->cpuData), d->expansionBytes/2, uint16_t(0x5555));
                d->ToDevice(DataDevice::CUDA, {0}, true);
            }
            serial.push_back(&serialCaches[index]);
            if (j % 2) views.push_back({batchCaches[index-1].cudaData, batchCaches[index].cudaData,
                                       capacity * dim, capacity * dim, past[b]});
        }
        std::vector<float> pos(lens[b]);
        for (int t = 0; t < lens[b]; ++t) pos[t] = positions[b] + t;
        Data p(FLOAT32, {1,lens[b]}, pos), slice;
        p.ToDevice(DataDevice::CUDA, {0}, true);
        slice.FakeFrom(kv, size_t(base) * columns * 2);
        slice.Resize({1,lens[b],columns});
        require(FastllmCudaDFlashMaterializeKVToCache(slice,norm,p,inv,serial,layers,lens[b],heads,dim,1.e-6f),
                "serial KV reference unavailable");
        base += lens[b];
    }
    Data cacheTable(INT8, {int(views.size() * sizeof(views[0]))});
    upload(cacheTable, views.data(), cacheTable.Count(0));
    FastllmCudaDFlashWriteAcceptedKV(kv, norm, inv, map, static_cast<const FastllmDFlashKvView*>(cacheTable.cudaData),
                                    layers, tokens, heads, dim, 1.e-6f);
    for (size_t i = 0; i < batchCaches.size(); ++i) {
        size_t count = batchCaches[i].expansionBytes / 2;
        require(read16(batchCaches[i], count) == read16(serialCaches[i], count), "batch KV or guard mismatch");
    }
    std::cout << "Accepted row gather and KV scatter match serial, including unwritten slots\n";
}
