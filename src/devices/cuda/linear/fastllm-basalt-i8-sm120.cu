// SM120 prefill with the alternate row-scaled INT8 projections in a Basalt archive.
#include "basalt-i8.h"
#include "fastllm.h"
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-device-scope.h"
#include "../../../../third_party/basalt_i8/i8_gemm.cu"

#include <atomic>
#include <fstream>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace fastllm {
namespace {
struct DeviceCopy {
    int device;
    void *data = nullptr;
    explicit DeviceCopy(int device) : device(device) {}
    ~DeviceCopy() {
        if (!data) return;
        CudaDeviceScope guard(std::vector<int>{device});
        cudaFree(data);
    }
};
struct Projection {
    BasaltI8Projection source;
    const void *descriptor;
    std::map<int, std::shared_ptr<DeviceCopy>> copies;
    std::shared_ptr<const BasaltI8Projection> second;
};
std::atomic<size_t> registeredCount{0};
std::mutex projectionsMutex;
std::unordered_map<const Data *, Projection> projections;

bool denseOn(const Data &d, int device) {
    if (!d.cudaData || d.dataDevice != CUDA || d.multiDeviceData || d.dataDeviceIds.size() != 1 ||
        d.dataDeviceIds[0] != device || d.dims.empty() || d.strides.size() != d.dims.size()) return false;
    uint64_t stride = 1;
    for (int i = int(d.dims.size()) - 1; i >= 0; --i) {
        if (d.strides[i] != stride || d.dims[i] <= 0) return false;
        stride *= d.dims[i];
    }
    return true;
}

std::shared_ptr<DeviceCopy> load(Projection &projection, int device, cudaStream_t stream) {
    auto found = projection.copies.find(device);
    if (found != projection.copies.end()) return found->second;
    const auto &src = projection.source;
    const size_t codes = size_t(src.out) * src.in, scales = size_t(src.out) * sizeof(float);
    std::ifstream archive(src.path, std::ios::binary);
    std::vector<char> host(codes + scales);
    auto readRows = [&](const BasaltI8Projection &plane, int start, int rows) {
        return archive.seekg(plane.codes).read(host.data() + size_t(start) * src.in, size_t(rows) * src.in) &&
               archive.seekg(plane.scales).read(host.data() + codes + size_t(start) * sizeof(float),
                                                size_t(rows) * sizeof(float));
    };
    const int firstRows = src.out - (projection.second ? projection.second->out : 0);
    if (!readRows(src, 0, firstRows) ||
        (projection.second && !readRows(*projection.second, firstRows, projection.second->out))) return {};
    if (src.valueHeads) {
        // The archive uses tiled GDN value heads. Restore both row planes in the
        // same order as Qwen4ExpModel::RestoreGgufWeights restores Q6_K rows.
        const auto original = host;
        const int group = src.valueHeads / src.keyHeads;
        for (int h = 0; h < src.valueHeads; ++h) {
            const size_t from = src.firstValueRow + ((h % group) * src.keyHeads + h / group) * src.headDim;
            const size_t to = src.firstValueRow + h * src.headDim;
            std::memcpy(host.data() + to * src.in, original.data() + from * src.in, size_t(src.headDim) * src.in);
            std::memcpy(host.data() + codes + to * sizeof(float), original.data() + codes + from * sizeof(float),
                        size_t(src.headDim) * sizeof(float));
        }
    }
    auto copy = std::make_shared<DeviceCopy>(device);
    if (cudaMalloc(&copy->data, host.size()) != cudaSuccess) {
        cudaGetLastError();
        return {};
    }
    if (cudaMemcpyAsync(copy->data, host.data(), host.size(), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess)
        throw std::runtime_error("Could not upload Basalt dense INT8 weights");
    projection.copies.emplace(device, copy);
    return copy;
}
}
void RegisterBasaltI8Projection(Data &weight, const BasaltI8Projection &source) {
    std::lock_guard<std::mutex> lock(projectionsMutex);
    projections.insert_or_assign(&weight, Projection{source, weight.ggmlTensor, {}});
    registeredCount.store(projections.size(), std::memory_order_release);
}
void RegisterBasaltI8Pair(Data &weight, const BasaltI8Projection &gate, const BasaltI8Projection &up) {
    if (gate.path != up.path || gate.in != up.in || gate.valueHeads || up.valueHeads ||
        int64_t(gate.out) + up.out > INT_MAX || weight.dims != std::vector<int>{gate.out + up.out, gate.in}) return;
    Projection pair{gate, weight.ggmlTensor, {}, std::make_shared<BasaltI8Projection>(up)};
    pair.source.out += up.out;
    std::lock_guard<std::mutex> lock(projectionsMutex);
    projections.insert_or_assign(&weight, std::move(pair));
    registeredCount.store(projections.size(), std::memory_order_release);
}
void ForgetBasaltI8Projection(const Data &weight) {
    if (!registeredCount.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lock(projectionsMutex);
    projections.erase(&weight);
    registeredCount.store(projections.size(), std::memory_order_release);
}
void ReleaseBasaltI8DeviceCopies(const Data &weight) {
    if (!registeredCount.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lock(projectionsMutex);
    auto it = projections.find(&weight);
    if (it != projections.end()) it->second.copies.clear();
}
bool TryBasaltI8Prefill(const Data &input, Data *const *weights, Data *const *outputs, int count) {
    if (!registeredCount.load(std::memory_order_acquire)) return false;
    if (input.dataType != FLOAT16 || input.dims.empty() || count < 1 || count > basalt_i8::kMaxSegments) return false;
    const int cols = input.dims.back();
    if (cols <= 0 || cols % 128) return false;
    const uint64_t rows = input.Count(0) / cols;
    if (rows < 256 || rows > INT_MAX || FastllmCudaRuntimeArch() != 120 || FastllmCudaGraphIsCapturingFast()) return false;
    const int device = FastllmCudaGetDevice();
    if (!denseOn(input, device)) return false;
    const auto stream = cudaStreamPerThread;
    basalt_i8::Segment segments[basalt_i8::kMaxSegments];
    std::shared_ptr<DeviceCopy> copies[basalt_i8::kMaxSegments];
    {
        std::lock_guard<std::mutex> lock(projectionsMutex);
        for (int i = 0; i < count; ++i) {
            const Data &weight = *weights[i], &out = *outputs[i];
            const auto it = projections.find(&weight);
            if (it == projections.end() || it->second.descriptor != weight.ggmlTensor || !weight.isModelWeight ||
                weight.isFake || weight.cudaDataBorrowed || out.dataType != FLOAT16 || !denseOn(out, device)) return false;
            // The additional shared-expert gate/up plane pays off on long prompts.
            // Keep the short-prompt projection and its decode working set intact.
            if (it->second.second && rows < 4096) return false;
            const auto &src = it->second.source;
            if (src.in != cols || weight.dims.size() != 2 || weight.dims[0] != src.out ||
                weight.dims[1] != src.in || out.Count(0) != rows * src.out) return false;
            copies[i] = load(it->second, device, stream);
            if (!copies[i]) return false;
            auto *plane = static_cast<const char *>(copies[i]->data);
            segments[i] = {plane, src.out, out.cudaData, src.out,
                           reinterpret_cast<const float *>(plane + size_t(src.in) * src.out), nullptr};
        }
    }
    void *activations = nullptr;
    if (FastllmCudaTryMalloc(&activations, basalt_i8::plane_bytes(rows, cols)) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS)
        return false;
    struct Scratch { void *p; ~Scratch(){ FastllmCudaFree(p); } } scratch{activations};
    basalt_i8::quantize(input.cudaData, basalt_i8::In::F16, rows, cols, cols, activations, stream);
    basalt_i8::gemm_segmented(segments, count, cols, activations, rows, basalt_i8::Epilogue::StoreFP16, stream);
    return true;
}
}

#include "qwen4-basalt-hc-prefill.cuh"
