#include "devices/cuda/fastllm-mxfp4-ep.h"
#include <cuda_runtime_api.h>
#include <array>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using Bytes = std::vector<uint8_t>;
using DeviceBuffer = std::unique_ptr<void, decltype(&cudaFree)>;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

DeviceBuffer allocate(size_t bytes) {
    void *p = nullptr;
    check(cudaMalloc(&p, bytes));
    return DeviceBuffer(p, cudaFree);
}

Bytes expert(int n, int k, int seed) {
    const size_t values = size_t(n) * k / 2;
    Bytes bytes(values + size_t(n) * k / 32);
    for (size_t i = 0; i < values; ++i) bytes[i] = uint8_t(i * 73 + (i >> 7) + seed);
    for (size_t i = values; i < bytes.size(); ++i) bytes[i] = uint8_t(115 + seed + (i % 12));
    return bytes;
}
}

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    try {
        size_t workspaceBytes = fastllm_mxfp4_tp8_workspace_bytes(0);
        if (!workspaceBytes) return 77;
        constexpr int experts = 256;
        std::array<Bytes, 4> reference{
            expert(512, 4096, 0), expert(512, 4096, 1),
            expert(4096, 256, 2), expert(4096, 256, 3)};
        std::vector<DeviceBuffer> inputs;
        for (const auto &bytes : reference) {
            inputs.push_back(allocate(bytes.size()));
            check(cudaMemcpy(inputs.back().get(), bytes.data(), bytes.size(), cudaMemcpyHostToDevice));
        }
        std::array<const void *, experts> gate, down;
        for (int e = 0; e < experts; ++e) {
            gate[e] = inputs[e % 2].get();
            down[e] = inputs[2 + e % 2].get();
        }
        std::array<int, 2 * experts> shifts;
        // Reject an unsupported scale before consuming any source.
        auto *firstScale = static_cast<uint8_t *>(inputs.front().get()) + 512 * 4096 / 2;
        check(cudaMemset(firstScale, 0, 1));
        if (fastllm_mxfp4_tp8_validate(gate.data(), down.data(), shifts.data()) != 0)
            throw std::runtime_error("accepted invalid scale");
        check(cudaMemcpy(firstScale, &reference.front()[512 * 4096 / 2], 1, cudaMemcpyHostToDevice));
        if (fastllm_mxfp4_tp8_validate(gate.data(), down.data(), shifts.data()) != 1)
            throw std::runtime_error(fastllm_mxfp4_ep_error());

        auto workspace = allocate(workspaceBytes);
        check(cudaMemset(workspace.get(), 0, workspaceBytes));
        auto layer = std::unique_ptr<void, decltype(&fastllm_mxfp4_ep_destroy)>(
            fastllm_mxfp4_tp8_create(gate.data(), down.data(), shifts.data(), workspace.get(), workspaceBytes),
            fastllm_mxfp4_ep_destroy);
        if (!layer) throw std::runtime_error(fastllm_mxfp4_ep_error());
        inputs.clear();
        auto staging = allocate(experts * (reference[0].size() + reference[2].size()));
        if (!fastllm_mxfp4_tp8_restore(layer.get(), staging.get()))
            throw std::runtime_error(fastllm_mxfp4_ep_error());
        check(cudaStreamSynchronize(cudaStreamPerThread));
        auto *source = static_cast<const uint8_t *>(staging.get());
        for (int leg = 0; leg < 2; ++leg) {
            Bytes actual(reference[2 * leg].size());
            for (int e = 0; e < experts; ++e) {
                check(cudaMemcpy(actual.data(), source, actual.size(), cudaMemcpyDeviceToHost));
                if (actual != reference[2 * leg + e % 2])
                    throw std::runtime_error("restored expert differs from the canonical bytes");
                source += actual.size();
            }
        }
        std::puts("TP8 PACKED STAGE PASS");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
