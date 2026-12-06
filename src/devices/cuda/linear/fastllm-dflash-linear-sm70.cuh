#include <mutex>
#include <unordered_map>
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

__global__ void ConvertBf16ToHalfVec(const uint4 * __restrict__ src, uint4 * __restrict__ dst, int vecs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= vecs) return;
    const uint4 v = src[idx];
    uint32_t aa[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        half2 x = __floats2half2_rn(__uint_as_float(aa[i] << 16), __uint_as_float(aa[i] & 0xffff0000u));
        memcpy(aa + i, &x, sizeof(x));
    }
    dst[idx] = make_uint4(aa[0], aa[1], aa[2], aa[3]);
}

template <int Warps, int Tile, int RowTiles, typename InT, typename OutT>
__global__ void Project(const InT * __restrict__ input, const uint8_t * __restrict__ weight,
                        const float * __restrict__ scales, OutT * __restrict__ out, int n, int k, int rows) {
#if __CUDA_ARCH__ == 700
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, tile = blockIdx.x;
    const int owner = (lane & 3) + ((lane & 16) >> 2), groups = k / 16;
    constexpr int teams = 32 / Tile;
    const int quad = (lane / 4) % 4, logical = quad * 8 + owner;
    const int split = warp * teams + logical / Tile, parts = teams * Warps;
    const int physicalCol = (tile * Tile + logical % Tile) % 32,
              physicalLane = PackedLane(physicalCol);
    __shared__ float partial[Warps * teams][8 * Tile];

    if constexpr (RowTiles == 1) {
        float acc[8] = {}, acc1[8] = {};
        for (int g = groups * split / parts; g < groups * (split + 1) / parts; ++g) {
            const uint4 w =
                reinterpret_cast<const uint4 *>(weight)[(size_t(tile / teams) * groups + g) * 32 + physicalLane];
            const uint4 *a = reinterpret_cast<const uint4 *>(input + size_t(min(owner, rows - 1)) * k + g * 16);
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const uint4 v = a[j];
                uint32_t aa[4] = {v.x, v.y, v.z, v.w};
                if constexpr (std::is_same_v<InT, __nv_bfloat16>) {
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        half2 x =
                            __floats2half2_rn(__uint_as_float(aa[i] << 16), __uint_as_float(aa[i] & 0xffff0000u));
                        memcpy(aa + i, &x, sizeof(x));
                    }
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
            const float val = sum * (scales[col] * 256.f);
            if constexpr (std::is_same_v<OutT, half>)
                out[size_t(i / Tile) * n + col] = __float2half_rn(val);
            else
                out[size_t(i / Tile) * n + col] = __float2bfloat16_rn(val);
        }
    } else {
        float acc[RowTiles][8] = {};
        for (int g = groups * split / parts; g < groups * (split + 1) / parts; ++g) {
            const uint4 w =
                reinterpret_cast<const uint4 *>(weight)[(size_t(tile / teams) * groups + g) * 32 + physicalLane];
            const unsigned words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                half2 lo0, hi0, lo1, hi1;
                fastllm::fp8sm70::fp8_decode_quad(words[j * 2 + 0], lo0, hi0);
                fastllm::fp8sm70::fp8_decode_quad(words[j * 2 + 1], lo1, hi1);
                uint32_t b0, b1, b2, b3;
                memcpy(&b0, &lo0, 4); memcpy(&b1, &hi0, 4);
                memcpy(&b2, &lo1, 4); memcpy(&b3, &hi1, 4);
#pragma unroll
                for (int rt = 0; rt < RowTiles; ++rt) {
                    const int rIdx = min(rt * 8 + owner, rows - 1);
                    const uint4 v = reinterpret_cast<const uint4 *>(input + size_t(rIdx) * k + g * 16)[j];
                    uint32_t aa[4] = {v.x, v.y, v.z, v.w};
                    if constexpr (std::is_same_v<InT, __nv_bfloat16>) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            half2 x =
                                __floats2half2_rn(__uint_as_float(aa[i] << 16), __uint_as_float(aa[i] & 0xffff0000u));
                            memcpy(aa + i, &x, sizeof(x));
                        }
                    }
                    fastllm::fp8sm70::Mma(acc[rt], aa[0], aa[1], b0, b1);
                    fastllm::fp8sm70::Mma(acc[rt], aa[2], aa[3], b2, b3);
                }
            }
        }
#pragma unroll
        for (int rt = 0; rt < RowTiles; ++rt) {
            const int rowBase = rt * 8;
            const int tileRows = min(8, rows - rowBase);
            if (tileRows <= 0) break;
            if (rt > 0) __syncthreads();
#pragma unroll
            for (int j = 0; j < 8; j++) {
                int row = (lane & 1) + ((lane & 16) >> 2) + (j & 2), col = (lane & 12) * 2 + (lane & 2) + (j & 5);
                partial[split][row * Tile + col % Tile] = acc[rt][j];
            }
            __syncthreads();
            for (int i = threadIdx.x; i < tileRows * Tile; i += blockDim.x) {
                float sum = 0;
#pragma unroll
                for (int w = 0; w < parts; w++)
                    sum += partial[w][i];
                const int col = tile * Tile + i % Tile;
                const float val = sum * (scales[col] * 256.f);
                if constexpr (std::is_same_v<OutT, half>)
                    out[size_t(rowBase + i / Tile) * n + col] = __float2half_rn(val);
                else
                    out[size_t(rowBase + i / Tile) * n + col] = __float2bfloat16_rn(val);
            }
        }
    }
#endif
}
#endif
} // namespace fastllm_dflash_sm70
namespace fastllm_dflash_sm70 {
inline half *GetFp16InputScratch(size_t inBytes, bool capturing) {
    static std::mutex mu;
    static std::unordered_map<int, std::pair<half *, size_t>> bufs;
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(mu);
    auto &entry = bufs[dev];
    if (entry.second < inBytes && !capturing) {
        const size_t allocBytes = std::max(inBytes, size_t(512) * 1024);
        half *nb = nullptr;
        if (cudaMalloc(&nb, allocBytes) == cudaSuccess) {
            if (entry.first) cudaFree(entry.first);
            entry = {nb, allocBytes};
        }
    }
    return (entry.first && entry.second >= inBytes) ? entry.first : nullptr;
}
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
    const size_t minHeadroom = 512ull << 20;
    if (bytes > INT_MAX || cudaMemGetInfo(&free, &total) != cudaSuccess ||
        free < bytes + minHeadroom)
        return false;
    cudaFuncAttributes attributes{};
    const auto probe = cudaFuncGetAttributes(&attributes, fastllm_dflash_sm70::Project<8, 32, 1, __nv_bfloat16, __nv_bfloat16>);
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
    fastllm_dflash_sm70::GetFp16InputScratch(512 * 1024, false);
    return true;
#else
    return false;
#endif
}
bool FastllmCudaDFlashProjectSm70(const fastllm::Data &x, const fastllm::Data &p, const fastllm::Data &w,
                                  fastllm::Data &y, bool outputHalf) {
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
    if (rows < 1 || rows > 32)
        return false;
    auto dims = x.dims;
    dims.back() = n;
    y.dataType = outputHalf ? FLOAT16 : BFLOAT16;
    y.UpdateUnitSize();
    y.dataDevice = DataDevice::CUDA;
    y.dataDeviceIds = p.dataDeviceIds;
    y.Resize(dims);
    y.Allocate(false);
    const auto *packed = static_cast<const uint8_t *>(p.cudaData);
    half *fp16In = nullptr;
    if (rows > 8) {
        const size_t inBytes = rows * size_t(k) * sizeof(half);
        cudaStreamCaptureStatus capSt = cudaStreamCaptureStatusNone;
        const bool capturing = (cudaStreamIsCapturing(cudaStreamPerThread, &capSt) == cudaSuccess &&
                                capSt != cudaStreamCaptureStatusNone);
        fp16In = fastllm_dflash_sm70::GetFp16InputScratch(inBytes, capturing);
        if (fp16In) {
            const int vecs = int((rows * size_t(k)) / 8);
            fastllm_dflash_sm70::ConvertBf16ToHalfVec<<<(vecs + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                static_cast<const uint4 *>(x.cudaData), reinterpret_cast<uint4 *>(fp16In), vecs);
        }
    }
    auto launchTyped = [&](auto warps, auto tile, auto rowTiles) {
        constexpr int W = decltype(warps)::value;
        constexpr int T = decltype(tile)::value;
        constexpr int RT = decltype(rowTiles)::value;
        if (fp16In != nullptr) {
            if (outputHalf) {
                fastllm_dflash_sm70::Project<W, T, RT, half, half>
                    <<<n / T, 32 * W, 0, cudaStreamPerThread>>>(
                        fp16In, packed,
                        reinterpret_cast<const float *>(packed + size_t(n) * k),
                        static_cast<half *>(y.cudaData), n, k, int(rows));
            } else {
                fastllm_dflash_sm70::Project<W, T, RT, half, __nv_bfloat16>
                    <<<n / T, 32 * W, 0, cudaStreamPerThread>>>(
                        fp16In, packed,
                        reinterpret_cast<const float *>(packed + size_t(n) * k),
                        static_cast<__nv_bfloat16 *>(y.cudaData), n, k, int(rows));
            }
        } else if (outputHalf) {
            fastllm_dflash_sm70::Project<W, T, RT, __nv_bfloat16, half>
                <<<n / T, 32 * W, 0, cudaStreamPerThread>>>(
                    static_cast<const __nv_bfloat16 *>(x.cudaData), packed,
                    reinterpret_cast<const float *>(packed + size_t(n) * k),
                    static_cast<half *>(y.cudaData), n, k, int(rows));
        } else {
            fastllm_dflash_sm70::Project<W, T, RT, __nv_bfloat16, __nv_bfloat16>
                <<<n / T, 32 * W, 0, cudaStreamPerThread>>>(
                    static_cast<const __nv_bfloat16 *>(x.cudaData), packed,
                    reinterpret_cast<const float *>(packed + size_t(n) * k),
                    static_cast<__nv_bfloat16 *>(y.cudaData), n, k, int(rows));
        }
    };
    auto launch = [&](auto warps, auto tile) {
        if (rows <= 8) launchTyped(warps, tile, std::integral_constant<int, 1>{});
        else if (rows <= 16) launchTyped(warps, tile, std::integral_constant<int, 2>{});
        else if (rows <= 24) launchTyped(warps, tile, std::integral_constant<int, 3>{});
        else launchTyped(warps, tile, std::integral_constant<int, 4>{});
    };
    using W8 = std::integral_constant<int, 8>;
    using W16 = std::integral_constant<int, 16>;
    using T16 = std::integral_constant<int, 16>;
    using T32 = std::integral_constant<int, 32>;
    // Keep 256 threads/block when RowTiles>=3 so register usage maintains >=3 blocks/SM occupancy.
    if (n < 16384 && k % 512 == 0 && rows <= 16)
        launch(W16{}, T16{});
    else if (n < 16384 && k % 256 == 0)
        launch(W8{}, T16{});
    else
        launch(W8{}, T32{});
    checkCudaErrors("DFlash SM70 projection", cudaGetLastError());
    return true;
#else
    return false;
#endif
}
