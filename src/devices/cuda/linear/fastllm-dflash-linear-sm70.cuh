// SPDX-License-Identifier: Apache-2.0
// Volta quad-pair tiling follows the FastLLM SM70 FP8 backend and 1Cat-vLLM
// (Apache-2.0, csrc/sm70_turbomind/ops/fp8_qpn8_sm70.cu).
#include "devices/cuda/fastllm-dflash-graph.h"
namespace fastllm_dflash_sm70 {
#ifndef USE_ROCM
__device__ __forceinline__ int PackedLane(int column) {
    return (column & 3) | ((column & 24) >> 1) | ((column & 4) << 2);
}

__global__ void Pack(const half *dense, const uint8_t *codes, uint8_t *packed,
                     float *scales, int k) {
    const int col = blockIdx.x, lane = PackedLane(col);
    __shared__ float scratch[128];
    float scale = 1.f;
    if (dense) {
        float m = 0.f;
        for (int j = threadIdx.x; j < k; j += blockDim.x)
            m = fmaxf(m, fabsf(float(dense[size_t(col) * k + j])));
        scratch[threadIdx.x] = m;
        __syncthreads();
        for (int stride = 64; stride; stride /= 2) {
            if (threadIdx.x < stride)
                scratch[threadIdx.x] = fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
            __syncthreads();
        }
        scale = scratch[0] > 0 ? scratch[0] / 448.f : 1.f;
        if (!threadIdx.x) scales[col] = scale;
    }
    for (int j = threadIdx.x; j < k; j += blockDim.x) {
        const size_t offset = ((size_t(col / 32) * (k / 16) + j / 16) * 32 + lane) * 16 + j % 16;
        packed[offset] = dense ? uint8_t(__nv_cvt_float_to_fp8(float(dense[size_t(col) * k + j]) / scale,
                                                               __NV_SATFINITE, __NV_E4M3))
                               : codes[size_t(col) * k + j];
    }
}

template <int Warps, int Tile>
__global__ void Project(const __nv_bfloat16 *input, const uint8_t *weight, const float *scales,
                        __nv_bfloat16 *out, int n, int k, int rows) {
#if __CUDA_ARCH__ == 700
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, tile = blockIdx.x;
    const int owner = (lane & 3) + ((lane & 16) >> 2), groups = k / 16;
    constexpr int teams = 32 / Tile;
    const int quad = (lane / 4) % 4, logical = quad * 8 + owner;
    const int split = warp * teams + logical / Tile, parts = teams * Warps;
    const int physicalCol = (tile * Tile + logical % Tile) % 32,
              physicalLane = PackedLane(physicalCol);
    float acc[8] = {}, acc1[8] = {};
    for (int g = groups * split / parts; g < groups * (split + 1) / parts; ++g) {
        const uint4 w =
            reinterpret_cast<const uint4 *>(weight)[(size_t(tile / teams) * groups + g) * 32 + physicalLane];
        const uint4 *a = reinterpret_cast<const uint4 *>(input + size_t(min(owner, rows - 1)) * k + g * 16);
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const uint4 v = a[j];
            uint32_t aa[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                half2 x =
                    __floats2half2_rn(__uint_as_float(aa[i] << 16), __uint_as_float(aa[i] & 0xffff0000u));
                memcpy(aa + i, &x, sizeof(x));
            }
            const unsigned words[2] = {j ? w.z : w.x, j ? w.w : w.y};
#pragma unroll
            for (int u = 0; u < 2; u++) {
                half2 lo, hi;
                fastllm::fp8sm70::fp8_decode_quad(words[u], lo, hi);
                uint32_t b0, b1;
                memcpy(&b0, &lo, 4);
                memcpy(&b1, &hi, 4);
                fastllm::fp8sm70::Mma(u == 0 ? acc : acc1, aa[u * 2], aa[u * 2 + 1], b0, b1);
            }
        }
    }
    __shared__ float partial[Warps * teams][8 * Tile];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int row = (lane & 1) + ((lane & 16) >> 2) + (j & 2), col = (lane & 12) * 2 + (lane & 2) + (j & 5);
        partial[split][row * Tile + col % Tile] = acc[j] + acc1[j];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < rows * Tile; i += blockDim.x) {
        float sum = 0;
#pragma unroll
        for (int w = 0; w < parts; w++)
            sum += partial[w][i];
        const int col = tile * Tile + i % Tile;
        out[size_t(i / Tile) * n + col] = __float2bfloat16_rn(sum * (scales[col] * 256.f));
    }
#endif
}
#endif
} // namespace fastllm_dflash_sm70
bool FastllmCudaDFlashPackSm70(const fastllm::Data &w, fastllm::Data &p) {
#ifndef USE_ROCM
    using namespace fastllm;
    if (w.dims.size() != 2 || !w.cudaData || w.IsRepacked || w.multiDeviceData ||
        w.dataDeviceIds != std::vector<int>{FastllmCudaGetDevice()} || !awq_sm70::Supported())
        return false;
    const int n = w.dims[0], k = w.dims[1];
    const bool dense = w.dataType == FLOAT16;
    if ((!dense &&
         !(w.dataType == FP8_E4M3 && w.blockK == 1 && w.blockM >= k && w.scales.size() == size_t(n))) ||
        n <= 0 || n % 32 || k < 128 || k % 128 || w.strides.size() != 2 || w.strides[0] != k ||
        w.strides[1] != 1)
        return false;
    const size_t bytes = size_t(n) * (k + sizeof(float));
    size_t free, total;
    if (bytes > INT_MAX || cudaMemGetInfo(&free, &total) != cudaSuccess ||
        double(free) < bytes + total * (1.0 - GetGpuMemRatio()))
        return false;
    cudaFuncAttributes attributes{};
    const auto probe = cudaFuncGetAttributes(&attributes, fastllm_dflash_sm70::Project<8, 32>);
    if (probe == cudaErrorInvalidDeviceFunction || probe == cudaErrorNoKernelImageForDevice)
        cudaGetLastError();
    if (probe != cudaSuccess || attributes.ptxVersion != 70)
        return false;
    p.dataType = INT8;
    p.UpdateUnitSize();
    p.dataDevice = DataDevice::CUDA;
    p.dataDeviceIds = w.dataDeviceIds;
    p.Resize({int(bytes)});
    auto status = FastllmCudaTryDirectMalloc(&p.cudaData, bytes);
    if (status == FASTLLM_CUDA_TRY_MALLOC_CAPACITY_FAILURE)
        return false;
    if (status != FASTLLM_CUDA_TRY_MALLOC_SUCCESS)
        throw std::runtime_error("DFlash SM70 weight allocation failed");
    p.directMemory = true;
    p.expansionSize = p.expansionBytes = bytes;
    auto *data = static_cast<uint8_t *>(p.cudaData);
    auto *scales = reinterpret_cast<float *>(data + size_t(n) * k);
    if (!dense)
        checkCudaErrors("DFlash FP8 scale upload",
                        cudaMemcpyAsync(scales, w.scales.data(), n * sizeof(float), cudaMemcpyHostToDevice,
                                        cudaStreamPerThread));
    fastllm_dflash_sm70::Pack<<<n, 128, 0, cudaStreamPerThread>>>(
        dense ? static_cast<const half *>(w.cudaData) : nullptr,
        dense ? nullptr : static_cast<const uint8_t *>(w.cudaData), data, scales, k);
    checkCudaErrors("DFlash SM70 weight preparation", cudaGetLastError());
    checkCudaErrors("DFlash SM70 weight preparation", cudaStreamSynchronize(cudaStreamPerThread));
    return true;
#else
    return false;
#endif
}
bool FastllmCudaDFlashProjectSm70(const fastllm::Data &x, const fastllm::Data &p, const fastllm::Data &w,
                                  fastllm::Data &y) {
#ifndef USE_ROCM
    using namespace fastllm;
    if (x.dataType != BFLOAT16 || x.dims.empty() || w.dims.size() != 2 || x.dims.back() != w.dims[1] ||
        !x.cudaData || uintptr_t(x.cudaData) % alignof(uint4) || !p.cudaData ||
        x.dataDeviceIds != p.dataDeviceIds || x.strides.size() != x.dims.size())
        return false;
    const int k = w.dims[1], n = w.dims[0];
    if (k < 128 || k % 128 || n <= 0 || n % 32 || p.dataType != INT8 || p.dims.size() != 1 ||
        size_t(p.dims[0]) != size_t(n) * (k + sizeof(float)))
        return false;
    size_t stride = 1;
    for (size_t i = x.dims.size(); i-- > 0;) {
        if (x.strides[i] != stride || x.dims[i] <= 0)
            return false;
        stride *= size_t(x.dims[i]);
    }
    const size_t rows = stride / k;
    if (rows < 1 || rows > 8)
        return false;
    auto dims = x.dims;
    dims.back() = n;
    y.dataType = BFLOAT16;
    y.UpdateUnitSize();
    y.dataDevice = DataDevice::CUDA;
    y.dataDeviceIds = p.dataDeviceIds;
    y.Resize(dims);
    y.Allocate(false);
    const auto *packed = static_cast<const uint8_t *>(p.cudaData);
    auto launch = [&](auto warps, auto tile) {
        fastllm_dflash_sm70::Project<decltype(warps)::value, decltype(tile)::value>
            <<<n / tile, 32 * warps, 0, cudaStreamPerThread>>>(
                static_cast<const __nv_bfloat16 *>(x.cudaData), packed,
                reinterpret_cast<const float *>(packed + size_t(n) * k),
                static_cast<__nv_bfloat16 *>(y.cudaData), n, k, rows);
    };
    // A smaller output tile gives the narrow projections enough blocks. Every
    // quad pair in a warp must execute exactly the same number of MMA calls.
    using W8 = std::integral_constant<int, 8>;
    using W16 = std::integral_constant<int, 16>;
    using T32 = std::integral_constant<int, 32>;
    if (n < 16384 && k % 512 == 0)
        launch(W16{}, W16{});
    else if (n < 16384 && k % 256 == 0)
        launch(W8{}, W16{});
    else
        launch(W8{}, T32{});
    checkCudaErrors("DFlash SM70 projection", cudaGetLastError());
    return true;
#else
    return false;
#endif
}
