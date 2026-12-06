// Resident SM70 NVFP4 experts. Both projections read the checkpoint's single
// device allocation in TurboMind layout, including during decode graph replay.
#pragma once

#include "../linear/fastllm-nvfp4-gate-sm70.cuh"

namespace fastllm {
namespace {
template<typename T>
__global__ void ReduceS884Routes(const half * __restrict__ products, const float * __restrict__ scores,
                                 const int * __restrict__ positions, T * __restrict__ output, int top, int hidden) {
    const int row = blockIdx.y;
    const int h2 = (blockIdx.x * blockDim.x + threadIdx.x);
    if (h2 * 2 >= hidden) return;
    float s0 = 0.f, s1 = 0.f;
    const int base = row * top;
    for (int j = 0; j < top; ++j) {
        const int route = base + j;
        const int pos = positions ? positions[route] : route;
        const float w = scores[route];
        const half2 v = reinterpret_cast<const half2 *>(products + size_t(pos) * hidden)[h2];
        const float2 fv = __half22float2(v);
        s0 = fmaf(w, fv.x, s0);
        s1 = fmaf(w, fv.y, s1);
    }
    const size_t outOff = size_t(row) * hidden + size_t(h2) * 2;
    if constexpr (std::is_same_v<T, float>) {
        *reinterpret_cast<float2 *>(output + outOff) = make_float2(s0, s1);
    } else if constexpr (std::is_same_v<T, half>) {
        *reinterpret_cast<half2 *>(output + outOff) = __float22half2_rn(make_float2(s0, s1));
    } else {
        output[outOff] = T(s0);
        output[outOff + 1] = T(s1);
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
    const bool indexed = rows <= 4 && routes <= 65535;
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
        legacy_experts::prefixCounts<<<1, 32, 0, stream>>>(offsets, experts);
        legacy_experts::sortRoutes<<<blocks, 256, 0, stream>>>(ids, offsets, positions, order, routes,
                                                               nullptr, nullptr, positions);
        auto gather = [&](auto *src) {
            legacy_experts::gather<<<routes, 256, 0, stream>>>(src, a, order, top, hidden);
        };
        if (input.dataType == FLOAT16) gather(static_cast<const half *>(input.cudaData));
        else if (input.dataType == FLOAT32) gather(static_cast<const float *>(input.cudaData));
        else gather(static_cast<const __nv_bfloat16 *>(input.cudaData));
        const bool gateOk = table->gateOperands
            ? awq_sm70::GroupedResidentNvfp4Prepared(table->gateOperands, experts, offsets, routes, hidden, 2 * inter, a, p, stream)
            : awq_sm70::GroupedResidentNvfp4(table->gateWeights, experts, offsets, routes, hidden, 2 * inter, a, p, descriptors, stream);
        if (!gateOk)
            throw std::runtime_error("SM70 NVFP4 grouped gate/up projection failed");
        projected.Resize({routes, 2 * inter});
        activation.Resize({routes, inter});
        if (!FastllmCudaSwiglu(projected, activation))
            throw std::runtime_error("SM70 NVFP4 grouped swiglu failed");
        const bool downOk = table->downOperands
            ? awq_sm70::GroupedResidentNvfp4Prepared(table->downOperands, experts, offsets, routes, inter, hidden, a, p, stream)
            : awq_sm70::GroupedResidentNvfp4(table->downWeights, experts, offsets, routes, inter, hidden, a, p, descriptors, stream);
        if (!downOk)
            throw std::runtime_error("SM70 NVFP4 grouped down projection failed");
    }
    auto reduce = [&](auto *dst) {
        const dim3 reduceGrid((hidden / 2 + 127) / 128, rows);
        ReduceS884Routes<<<reduceGrid, 128, 0, stream>>>(p, mix, positions, dst, top, hidden);
    };
    if (output.dataType == FLOAT16) reduce(static_cast<half *>(output.cudaData));
    else if (output.dataType == FLOAT32) reduce(static_cast<float *>(output.cudaData));
    else reduce(static_cast<__nv_bfloat16 *>(output.cudaData));
    legacy_experts::check(cudaGetLastError());
}
}
