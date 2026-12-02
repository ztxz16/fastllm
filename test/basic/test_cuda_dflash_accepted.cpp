#include "fastllm.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-dflash-graph.h"
#include <cstring>
#include <iostream>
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
    checkDeviceProposals(1024, 1.f);
    checkDeviceProposals(65536, .95f); // Multi-CTA in-place softmax and top-p scratch reuse.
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
