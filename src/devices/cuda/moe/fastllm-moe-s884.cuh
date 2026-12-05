// Resident SM70 NVFP4 experts. Both projections read the checkpoint's single
// device allocation in TurboMind layout, including during decode graph replay.
#pragma once

#include "../linear/fastllm-nvfp4-gate-sm70.cuh"

namespace fastllm {
namespace {
template<typename T>
__global__ void ReduceS884Routes(const half *products, const float *scores, const int *positions,
                                 T *output, int top, int hidden) {
    const int row = blockIdx.x;
    for (int h = threadIdx.x; h < hidden; h += blockDim.x) {
        float sum = 0.f;
        for (int j = 0; j < top; ++j) {
            const int route = row * top + j;
            const int pos = positions ? positions[route] : route;
            sum += scores[route] * __half2float(products[size_t(pos) * hidden + h]);
        }
        output[size_t(row) * hidden + h] = T(sum);
    }
}
}

void RunCudaSm70PackedMoe(const Data &input, const Data &indices, const Data &scores, Data &output,
                         Data &activation, Data &projected, Data &metadata, Data **weights, int count) {
    if (input.dims.size() != 2 || indices.dims.size() != 2 || indices.dims != scores.dims ||
        input.dims[0] != indices.dims[0] || !input.cudaData || !indices.cudaData || !scores.cudaData ||
        indices.dataType != INT32 || scores.dataType != FLOAT32 ||
        (input.dataType != FLOAT16 && input.dataType != FLOAT32 && input.dataType != BFLOAT16) ||
        !weights || count < 4 || !weights[3] || weights[3]->dims.size() != 2)
        throw std::invalid_argument("Invalid SM70 NVFP4 expert inputs");
    const int rows = input.dims[0], top = indices.dims[1], experts = count / 2 - 1;
    const int hidden = input.dims[1], inter = weights[3]->dims[1];
    if (rows <= 0 || top <= 0 || top > experts || rows > INT_MAX / top ||
        inter <= 0 || inter > INT_MAX / 2 || hidden <= 0 || inter % 32 || hidden % 32)
        throw std::invalid_argument("Invalid SM70 NVFP4 expert shape");
    const int routes = rows * top;
    FastllmMoeNVFP4ExpertTable *table = nullptr;
    if (!FastllmGetMoeNVFP4ExpertTable(weights, count, hidden, inter, table, true))
        throw std::runtime_error("SM70 NVFP4 expert table is unavailable");
    const auto stream = cudaStreamPerThread;
    const auto *ids = static_cast<const int *>(indices.cudaData);
    const auto *mix = static_cast<const float *>(scores.cudaData);
    auto prepare = [&](Data &data, DataType type, const std::vector<int> &shape) {
        if (data.expansionSize && (data.dataType != type || !data.cudaData)) data.FreeSpace();
        data.dataDevice = CUDA;
        data.dataDeviceIds = input.dataDeviceIds;
        data.dataType = type;
        data.Resize(shape);
        data.Allocate(false);
    };
    prepare(output, input.dataType, input.dims);
    const bool indexed = rows <= 8 && routes <= 65535;
    prepare(activation, FLOAT16, {routes, indexed ? inter : std::max(hidden, inter)});
    prepare(projected, FLOAT16, {routes, indexed ? hidden : std::max(2 * inter, hidden)});
    auto *a = static_cast<half *>(activation.cudaData);
    auto *p = static_cast<half *>(projected.cudaData);
    int *positions = nullptr;
    if (indexed) {
        const dim3 gateGrid(inter / 32, 1, routes), downGrid(hidden / 32, 1, routes);
        auto gate = [&](auto *src) {
            sm70gate::GateUpSwiglu<1, true, true><<<gateGrid, sm70gate::kThreads, 0, stream>>>(
                nullptr, nullptr, src, a, hidden, 2 * inter, 1, table->gateWeights, ids, top);
        };
        if (input.dataType == FLOAT16) gate(static_cast<const half *>(input.cudaData));
        else if (input.dataType == FLOAT32) gate(static_cast<const float *>(input.cudaData));
        else gate(static_cast<const __nv_bfloat16 *>(input.cudaData));
        sm70gate::GateUpSwiglu<1, false, true><<<downGrid, sm70gate::kThreads / 2, 0, stream>>>(
            nullptr, nullptr, a, p, inter, hidden, 1, table->downWeights, ids, top);
    } else {
        // Offsets, both route permutations, and two device pointer descriptors
        // per expert. The two projections reuse the same descriptor workspace.
        const size_t descriptorOffset = (size_t(experts + 1) + 2 * size_t(routes) + 3) / 4 * 4;
        const size_t words = descriptorOffset + awq_sm70::ResidentNvfp4WorkspaceBytes(experts) / sizeof(int);
        if (words > INT_MAX) throw std::overflow_error("SM70 NVFP4 route metadata is too large");
        prepare(metadata, INT32, {int(words)});
        auto *offsets = static_cast<int *>(metadata.cudaData);
        positions = offsets + experts + 1;
        int *order = positions + routes;
        void *descriptors = offsets + descriptorOffset;
        legacy_experts::check(cudaMemsetAsync(offsets, 0, experts * sizeof(int), stream));
        const int blocks = (routes - 1) / 256 + 1;
        legacy_experts::rankRoutes<<<blocks, 256, 0, stream>>>(ids, offsets, positions, experts, routes);
        legacy_experts::prefixCounts<<<1, 1, 0, stream>>>(offsets, experts);
        legacy_experts::sortRoutes<<<blocks, 256, 0, stream>>>(ids, offsets, positions, order, routes,
                                                               nullptr, nullptr, positions);
        auto gather = [&](auto *src) {
            legacy_experts::gather<<<routes, 256, 0, stream>>>(src, a, order, top, hidden);
        };
        if (input.dataType == FLOAT16) gather(static_cast<const half *>(input.cudaData));
        else if (input.dataType == FLOAT32) gather(static_cast<const float *>(input.cudaData));
        else gather(static_cast<const __nv_bfloat16 *>(input.cudaData));
        if (!awq_sm70::GroupedResidentNvfp4(table->gateWeights, experts, offsets, routes, hidden, 2 * inter,
                                            a, p, descriptors, stream))
            throw std::runtime_error("SM70 NVFP4 grouped gate/up projection failed");
        projected.Resize({routes, 2 * inter});
        activation.Resize({routes, inter});
        if (!FastllmCudaSwiglu(projected, activation) ||
            !awq_sm70::GroupedResidentNvfp4(table->downWeights, experts, offsets, routes, inter, hidden,
                                            a, p, descriptors, stream))
            throw std::runtime_error("SM70 NVFP4 grouped down projection failed");
    }
    auto reduce = [&](auto *dst) {
        ReduceS884Routes<<<rows, 256, 0, stream>>>(p, mix, positions, dst, top, hidden);
    };
    if (output.dataType == FLOAT16) reduce(static_cast<half *>(output.cudaData));
    else if (output.dataType == FLOAT32) reduce(static_cast<float *>(output.cudaData));
    else reduce(static_cast<__nv_bfloat16 *>(output.cudaData));
    legacy_experts::check(cudaGetLastError());
}
}
