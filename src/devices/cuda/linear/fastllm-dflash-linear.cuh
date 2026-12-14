#include "devices/cuda/fastllm-dflash-graph.h"
#include "devices/cuda/fastllm-mma16816.cuh"
#include <atomic>
#include <mutex>
#include <unordered_map>
// SPDX-License-Identifier: Apache-2.0
// Volta quad-pair tiling follows the FastLLM SM70 FP8 backend and 1Cat-vLLM
// (Apache-2.0, csrc/sm70_turbomind/ops/fp8_qpn8_sm70.cu).
namespace fastllm_dflash_linear {
#ifndef USE_ROCM
__device__ __forceinline__ __nv_bfloat16 FastFloatToBf16Rne(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        uint16_t b = uint16_t((u >> 16) | 0x0040u);
        __nv_bfloat16 r; memcpy(&r, &b, 2); return r;
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    uint16_t b = uint16_t(u >> 16);
    __nv_bfloat16 r; memcpy(&r, &b, 2); return r;
}

__device__ __forceinline__ float FastRoundToBf16Float(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return __uint_as_float((u & 0xffff0000u) | 0x00400000u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}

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

__device__ __forceinline__ uint4 LoadGlobalCsU4DFlash(const uint4 *p) {
    uint4 v{0u, 0u, 0u, 0u};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
    v = *p;
#endif
    return v;
}

template <int Warps, int Tile, int RowTiles, typename InT, typename OutT>
__global__ void Project(const InT * __restrict__ input, const uint8_t * __restrict__ weight,
                        const float * __restrict__ scales, OutT * __restrict__ out, int n, int k, int rows) {
#if (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 750 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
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
            const uint4 w = LoadGlobalCsU4DFlash(
                reinterpret_cast<const uint4 *>(weight) + (size_t(tile / teams) * groups + g) * 32 + physicalLane);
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
                out[size_t(i / Tile) * n + col] = FastFloatToBf16Rne(val);
        }
    } else {
        float acc[RowTiles][8] = {};
        for (int g = groups * split / parts; g < groups * (split + 1) / parts; ++g) {
            const uint4 w = LoadGlobalCsU4DFlash(
                reinterpret_cast<const uint4 *>(weight) + (size_t(tile / teams) * groups + g) * 32 + physicalLane);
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
                    out[size_t(rowBase + i / Tile) * n + col] = FastFloatToBf16Rne(val);
            }
        }
    }
#endif
}
template <int Warps, int Tile>
__global__ void ProjectSwiglu(const __nv_bfloat16 * __restrict__ input, const uint8_t * __restrict__ weight,
                              const float * __restrict__ scales, __nv_bfloat16 * __restrict__ out,
                              int halfN, int k, int rows) {
#if (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 750 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, tile = blockIdx.x;
    const int owner = (lane & 3) + ((lane & 16) >> 2), groups = k / 16;
    constexpr int teams = 32 / Tile;
    const int quad = (lane / 4) % 4, logical = quad * 8 + owner;
    const int split = warp * teams + logical / Tile, parts = teams * Warps;
    const int physicalCol = (tile * Tile + logical % Tile) % 32,
              physicalLane = PackedLane(physicalCol);
    const int halfTileGroups = (halfN / 32);
    const uint4 *wBase = reinterpret_cast<const uint4 *>(weight);
    const size_t gateGroupBase = size_t(tile / teams) * groups;
    const size_t upGroupBase = size_t(tile / teams + halfTileGroups) * groups;
    __shared__ float partialG[Warps * teams][8 * Tile];
    __shared__ float partialU[Warps * teams][8 * Tile];

    float accG[8] = {}, accU[8] = {};
    for (int g = groups * split / parts; g < groups * (split + 1) / parts; ++g) {
        const uint4 wG = LoadGlobalCsU4DFlash(wBase + (gateGroupBase + g) * 32 + physicalLane);
        const uint4 wU = LoadGlobalCsU4DFlash(wBase + (upGroupBase + g) * 32 + physicalLane);
        const uint4 *a = reinterpret_cast<const uint4 *>(input + size_t(min(owner, rows - 1)) * k + g * 16);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint4 v = a[j];
            uint32_t aa[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                half2 x = __floats2half2_rn(__uint_as_float(aa[i] << 16), __uint_as_float(aa[i] & 0xffff0000u));
                memcpy(aa + i, &x, sizeof(x));
            }
            const unsigned wgWords[2] = {j ? wG.z : wG.x, j ? wG.w : wG.y};
            const unsigned wuWords[2] = {j ? wU.z : wU.x, j ? wU.w : wU.y};
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                half2 loG, hiG, loU, hiU;
                fastllm::fp8sm70::fp8_decode_quad(wgWords[u], loG, hiG);
                fastllm::fp8sm70::fp8_decode_quad(wuWords[u], loU, hiU);
                uint32_t bg0, bg1, bu0, bu1;
                memcpy(&bg0, &loG, 4); memcpy(&bg1, &hiG, 4);
                memcpy(&bu0, &loU, 4); memcpy(&bu1, &hiU, 4);
                fastllm::fp8sm70::Mma(accG, aa[u * 2], aa[u * 2 + 1], bg0, bg1);
                fastllm::fp8sm70::Mma(accU, aa[u * 2], aa[u * 2 + 1], bu0, bu1);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int row = (lane & 1) + ((lane & 16) >> 2) + (j & 2), col = (lane & 12) * 2 + (lane & 2) + (j & 5);
        const int idx = row * Tile + col % Tile;
        partialG[split][idx] = accG[j];
        partialU[split][idx] = accU[j];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < rows * Tile; i += blockDim.x) {
        float sumG = 0.f, sumU = 0.f;
#pragma unroll
        for (int w = 0; w < parts; ++w) {
            sumG += partialG[w][i];
            sumU += partialU[w][i];
        }
        const int col = tile * Tile + i % Tile;
        const float gx = FastRoundToBf16Float(sumG * (scales[col] * 256.f));
        const float uy = FastRoundToBf16Float(sumU * (scales[halfN + col] * 256.f));
        out[size_t(i / Tile) * halfN + col] = FastFloatToBf16Rne((gx / (1.0f + __expf(-gx))) * uy);
    }
#endif
}
#endif
} // namespace fastllm_dflash_linear
namespace fastllm_dflash_linear {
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
} // namespace fastllm_dflash_linear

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
    const auto probe = cudaFuncGetAttributes(&attributes, fastllm_dflash_linear::Project<8, 32, 1, __nv_bfloat16, __nv_bfloat16>);
    if (probe == cudaErrorInvalidDeviceFunction || probe == cudaErrorNoKernelImageForDevice)
        cudaGetLastError();
    if (probe != cudaSuccess || (attributes.ptxVersion != 70 && attributes.ptxVersion != 120))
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
        throw std::runtime_error("DFlash weight allocation failed");
    p.directMemory = true;
    p.expansionSize = p.expansionBytes = bytes;
    auto *data = static_cast<uint8_t *>(p.cudaData);
    auto *scales = reinterpret_cast<float *>(data + size_t(n) * k);
    if (!dense)
        checkCudaErrors("DFlash FP8 scale upload",
                        cudaMemcpyAsync(scales, w.scales.data(), n * sizeof(float), cudaMemcpyHostToDevice,
                                        cudaStreamPerThread));
    fastllm_dflash_linear::Pack<<<n, 128, 0, cudaStreamPerThread>>>(
        dense ? static_cast<const half *>(w.cudaData) : nullptr,
        dense ? nullptr : static_cast<const uint8_t *>(w.cudaData), data, scales, k);
    checkCudaErrors("DFlash weight preparation", cudaGetLastError());
    checkCudaErrors("DFlash weight preparation", cudaStreamSynchronize(cudaStreamPerThread));
    fastllm_dflash_linear::GetFp16InputScratch(512 * 1024, false);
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
        fp16In = fastllm_dflash_linear::GetFp16InputScratch(inBytes, capturing);
        if (fp16In) {
            const int vecs = int((rows * size_t(k)) / 8);
            fastllm_dflash_linear::ConvertBf16ToHalfVec<<<(vecs + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                static_cast<const uint4 *>(x.cudaData), reinterpret_cast<uint4 *>(fp16In), vecs);
        }
    }
    auto launchTyped = [&](auto warps, auto tile, auto rowTiles) {
        constexpr int W = decltype(warps)::value;
        constexpr int T = decltype(tile)::value;
        constexpr int RT = decltype(rowTiles)::value;
        if (fp16In != nullptr) {
            if (outputHalf) {
                fastllm_dflash_linear::Project<W, T, RT, half, half>
                    <<<n / T, 32 * W, 0, cudaStreamPerThread>>>(
                        fp16In, packed,
                        reinterpret_cast<const float *>(packed + size_t(n) * k),
                        static_cast<half *>(y.cudaData), n, k, int(rows));
            } else {
                fastllm_dflash_linear::Project<W, T, RT, half, __nv_bfloat16>
                    <<<n / T, 32 * W, 0, cudaStreamPerThread>>>(
                        fp16In, packed,
                        reinterpret_cast<const float *>(packed + size_t(n) * k),
                        static_cast<__nv_bfloat16 *>(y.cudaData), n, k, int(rows));
            }
        } else if (outputHalf) {
            fastllm_dflash_linear::Project<W, T, RT, __nv_bfloat16, half>
                <<<n / T, 32 * W, 0, cudaStreamPerThread>>>(
                    static_cast<const __nv_bfloat16 *>(x.cudaData), packed,
                    reinterpret_cast<const float *>(packed + size_t(n) * k),
                    static_cast<half *>(y.cudaData), n, k, int(rows));
        } else {
            fastllm_dflash_linear::Project<W, T, RT, __nv_bfloat16, __nv_bfloat16>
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
    using T8 = std::integral_constant<int, 8>;
    using T16 = std::integral_constant<int, 16>;
    using T32 = std::integral_constant<int, 32>;
    // Keep 256 threads/block when RowTiles>=3 so register usage maintains >=3 blocks/SM occupancy.
    // For narrow projections (n <= 512, e.g. dynamic_projection), T8 doubles SM occupancy (64 vs 32 CTAs).
    if (n <= 512 && k % 1024 == 0 && rows <= 8)
        launch(W16{}, T8{});
    else if (n <= 512 && k % 512 == 0 && rows <= 8)
        launch(W8{}, T8{});
    else if (n < 16384 && k % 512 == 0 && rows <= 16)
        launch(W16{}, T16{});
    else if (n < 16384 && k % 256 == 0)
        launch(W8{}, T16{});
    else
        launch(W8{}, T32{});
    checkCudaErrors("DFlash projection", cudaGetLastError());
    return true;
#else
    return false;
#endif
}

bool FastllmCudaDFlashProjectSwigluSm70(const fastllm::Data &x, const fastllm::Data &p, const fastllm::Data &w,
                                        fastllm::Data &y) {
#ifndef USE_ROCM
    using namespace fastllm;
    if (x.dataType != BFLOAT16 || x.dims.empty() || w.dims.size() != 2 || x.dims.back() != w.dims[1] ||
        !x.cudaData || uintptr_t(x.cudaData) % alignof(uint4) || !p.cudaData ||
        x.dataDeviceIds != p.dataDeviceIds || x.strides.size() != x.dims.size())
        return false;
    const int k = w.dims[1], n = w.dims[0];
    if (k < 256 || (k % 256) != 0 || n <= 0 || (n % 64) != 0 || p.dataType != INT8 || p.dims.size() != 1 ||
        size_t(p.dims[0]) != size_t(n) * (k + sizeof(float)))
        return false;
    size_t stride = 1;
    for (size_t i = x.dims.size(); i-- > 0;) {
        if (x.strides[i] != stride || x.dims[i] <= 0) return false;
        stride *= size_t(x.dims[i]);
    }
    const size_t rows = stride / k;
    if (rows < 1 || rows > 8) return false;
    const int halfN = n / 2;
    auto dims = x.dims;
    dims.back() = halfN;
    y.dataType = BFLOAT16;
    y.UpdateUnitSize();
    y.dataDevice = DataDevice::CUDA;
    y.dataDeviceIds = p.dataDeviceIds;
    y.Resize(dims);
    y.Allocate(false);
    const auto *packed = static_cast<const uint8_t *>(p.cudaData);
    if (k % 512 == 0) {
        fastllm_dflash_linear::ProjectSwiglu<16, 16><<<halfN / 16, 512, 0, cudaStreamPerThread>>>(
            static_cast<const __nv_bfloat16 *>(x.cudaData), packed,
            reinterpret_cast<const float *>(packed + size_t(n) * k),
            static_cast<__nv_bfloat16 *>(y.cudaData), halfN, k, int(rows));
    } else {
        fastllm_dflash_linear::ProjectSwiglu<8, 16><<<halfN / 16, 256, 0, cudaStreamPerThread>>>(
            static_cast<const __nv_bfloat16 *>(x.cudaData), packed,
            reinterpret_cast<const float *>(packed + size_t(n) * k),
            static_cast<__nv_bfloat16 *>(y.cudaData), halfN, k, int(rows));
    }
    checkCudaErrors("DFlash fused projection swiglu", cudaGetLastError());
    return true;
#else
    return false;
#endif
}

namespace fastllm_dflash_linear {
#ifndef USE_ROCM
__device__ __forceinline__ uint4 LoadBf16As8Half(const __nv_bfloat16 * __restrict__ ptr) {
    const uint4 v = __ldg(reinterpret_cast<const uint4 *>(ptr));
    uint32_t aa[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const half2 h = __floats2half2_rn(__uint_as_float(aa[i] << 16), __uint_as_float(aa[i] & 0xffff0000u));
        memcpy(aa + i, &h, sizeof(h));
    }
    return make_uint4(aa[0], aa[1], aa[2], aa[3]);
}

template <int MWarps, int KWarps, typename OutT>
__global__ __launch_bounds__(MWarps * KWarps * 32)
void ProjectDenseFp16(const __nv_bfloat16 * __restrict__ X,
                      const half * __restrict__ W,
                      OutT * __restrict__ Y,
                      int M, int K, int N) {
#if (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 750 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
    constexpr int kThreads = MWarps * KWarps * 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int mWarp = (MWarps == 1) ? 0 : (warp % MWarps);
    const int kWarp = (MWarps == 1) ? warp : (warp / MWarps);
#if __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200
    const int qp = lane & 3;
    const int r = lane >> 2;
#else
    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) | ((lane & 16) >> 2);
#endif

    const int colBase = blockIdx.x * 8;
    const half * __restrict__ wRow = W + size_t(colBase + r) * K;
    const int rowIdx = mWarp * 8 + r;
    const bool validRow = (rowIdx < M);
    const __nv_bfloat16 * __restrict__ xRow = validRow ? (X + size_t(rowIdx) * K) : nullptr;

    const int totalSteps = K >> 5;
    const int perPart = totalSteps / KWarps;
    const int rem = totalSteps % KWarps;
    const int stepBegin = kWarp * perPart + (kWarp < rem ? kWarp : rem);
    const int stepEnd = stepBegin + perPart + (kWarp < rem ? 1 : 0);

#if __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200
    float frag[4] = {};
#pragma unroll 4
    for(int s=stepBegin;s<stepEnd;++s) {
        const int k = s*32 + qp*8;
        const uint4 a = LoadGlobalCsU4DFlash(reinterpret_cast<const uint4 *>(wRow+k));
        const uint4 b = make_uint4(0,0,0,0);
        const uint4 x = validRow ? LoadBf16As8Half(xRow+k) : make_uint4(0,0,0,0);
        fastllm::mma16816::mma(frag,a.x,b.x,a.y,b.y,x.x,x.y);
        fastllm::mma16816::mma(frag,a.z,b.z,a.w,b.w,x.z,x.w);
    }
    __shared__ float smem[KWarps][MWarps*64];
    float *slot = &smem[kWarp][mWarp*64 + qp*16 + r];
    slot[0] = frag[0];
    slot[8] = frag[1];
#else
    float acc[8] = {};
    int s = stepBegin;
    for (; s + 1 < stepEnd; s += 2) {
        const int kOff0 = (s << 5) + (qp << 3);
        const int kOff1 = ((s + 1) << 5) + (qp << 3);
        const uint4 w0 = LoadGlobalCsU4DFlash(reinterpret_cast<const uint4 *>(wRow + kOff0));
        const uint4 w1 = LoadGlobalCsU4DFlash(reinterpret_cast<const uint4 *>(wRow + kOff1));
        uint4 a0 = make_uint4(0, 0, 0, 0);
        uint4 a1 = make_uint4(0, 0, 0, 0);
        if (validRow) {
            a0 = LoadBf16As8Half(xRow + kOff0);
            a1 = LoadBf16As8Half(xRow + kOff1);
        }
        fastllm::fp8sm70::Mma(acc, a0.x, a0.y, w0.x, w0.y);
        fastllm::fp8sm70::Mma(acc, a0.z, a0.w, w0.z, w0.w);
        fastllm::fp8sm70::Mma(acc, a1.x, a1.y, w1.x, w1.y);
        fastllm::fp8sm70::Mma(acc, a1.z, a1.w, w1.z, w1.w);
    }
    for (; s < stepEnd; ++s) {
        const int kOff = (s << 5) + (qp << 3);
        const uint4 w = LoadGlobalCsU4DFlash(reinterpret_cast<const uint4 *>(wRow + kOff));
        uint4 a = make_uint4(0, 0, 0, 0);
        if (validRow) a = LoadBf16As8Half(xRow + kOff);
        fastllm::fp8sm70::Mma(acc, a.x, a.y, w.x, w.y);
        fastllm::fp8sm70::Mma(acc, a.z, a.w, w.z, w.w);
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 4);
        acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], 8);
    }

    __shared__ float smem[KWarps][MWarps * 64];
    if (qp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            smem[kWarp][mWarp * 64 + rr * 8 + cc] = acc[i];
        }
    }
#endif
    __syncthreads();

    const int totalOut = M * 8;
    for (int idx = tid; idx < totalOut; idx += kThreads) {
        float sum = 0.0f;
#pragma unroll
        for (int kw = 0; kw < KWarps; ++kw) sum += smem[kw][idx];
        const size_t outIdx = size_t(idx >> 3) * N + colBase + (idx & 7);
        if constexpr (std::is_same_v<OutT, half>) Y[outIdx] = __float2half_rn(sum);
        else Y[outIdx] = FastFloatToBf16Rne(sum);
    }
#endif
}

template <int KWarps, typename OutT>
__global__ __launch_bounds__(KWarps * 32)
void ProjectDenseFp16NT2(const __nv_bfloat16 * __restrict__ X,
                         const half * __restrict__ W,
                         OutT * __restrict__ Y,
                         int M, int K, int N) {
#if (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 750 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
    constexpr int kThreads = KWarps * 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int kWarp = tid >> 5;
#if __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200
    const int qp = lane & 3;
    const int r = lane >> 2;
#else
    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) | ((lane & 16) >> 2);
#endif

    const int colBase = blockIdx.x * 16;
    const half * __restrict__ wRow0 = W + size_t(colBase + r) * K;
    const half * __restrict__ wRow1 = W + size_t(colBase + 8 + r) * K;
    const bool validRow = (r < M);
    const __nv_bfloat16 * __restrict__ xRow = validRow ? (X + size_t(r) * K) : nullptr;

    const int totalSteps = K >> 5;
    const int perPart = totalSteps / KWarps;
    const int rem = totalSteps % KWarps;
    const int stepBegin = kWarp * perPart + (kWarp < rem ? kWarp : rem);
    const int stepEnd = stepBegin + perPart + (kWarp < rem ? 1 : 0);

#if __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200
    float frag[4] = {};
#pragma unroll 4
    for(int s=stepBegin;s<stepEnd;++s) {
        const int k = s*32 + qp*8;
        const uint4 a = LoadGlobalCsU4DFlash(reinterpret_cast<const uint4 *>(wRow0+k));
        const uint4 b = LoadGlobalCsU4DFlash(reinterpret_cast<const uint4 *>(wRow1+k));
        const uint4 x = validRow ? LoadBf16As8Half(xRow+k) : make_uint4(0,0,0,0);
        fastllm::mma16816::mma(frag,a.x,b.x,a.y,b.y,x.x,x.y);
        fastllm::mma16816::mma(frag,a.z,b.z,a.w,b.w,x.z,x.w);
    }
    __shared__ float smem[KWarps][128];
#pragma unroll
    for(int i=0;i<4;i++) smem[kWarp][(qp*2+(i&1))*16+r+(i>>1)*8]=frag[i];
#else
    float acc0[8] = {};
    float acc1[8] = {};
    int s = stepBegin;
    for (; s + 1 < stepEnd; s += 2) {
        const int kOff0 = (s << 5) + (qp << 3);
        const int kOff1 = ((s + 1) << 5) + (qp << 3);
        const uint4 w00 = LoadGlobalCsU4DFlash(reinterpret_cast<const uint4 *>(wRow0 + kOff0));
        const uint4 w01 = LoadGlobalCsU4DFlash(reinterpret_cast<const uint4 *>(wRow0 + kOff1));
        const uint4 w10 = LoadGlobalCsU4DFlash(reinterpret_cast<const uint4 *>(wRow1 + kOff0));
        const uint4 w11 = LoadGlobalCsU4DFlash(reinterpret_cast<const uint4 *>(wRow1 + kOff1));
        uint4 x0 = make_uint4(0, 0, 0, 0);
        uint4 x1 = make_uint4(0, 0, 0, 0);
        if (validRow) {
            x0 = LoadBf16As8Half(xRow + kOff0);
            x1 = LoadBf16As8Half(xRow + kOff1);
        }
        fastllm::fp8sm70::Mma(acc0, x0.x, x0.y, w00.x, w00.y);
        fastllm::fp8sm70::Mma(acc0, x0.z, x0.w, w00.z, w00.w);
        fastllm::fp8sm70::Mma(acc0, x1.x, x1.y, w01.x, w01.y);
        fastllm::fp8sm70::Mma(acc0, x1.z, x1.w, w01.z, w01.w);
        fastllm::fp8sm70::Mma(acc1, x0.x, x0.y, w10.x, w10.y);
        fastllm::fp8sm70::Mma(acc1, x0.z, x0.w, w10.z, w10.w);
        fastllm::fp8sm70::Mma(acc1, x1.x, x1.y, w11.x, w11.y);
        fastllm::fp8sm70::Mma(acc1, x1.z, x1.w, w11.z, w11.w);
    }
    if (s < stepEnd) {
        const int kOff = (s << 5) + (qp << 3);
        const uint4 w0 = LoadGlobalCsU4DFlash(reinterpret_cast<const uint4 *>(wRow0 + kOff));
        const uint4 w1 = LoadGlobalCsU4DFlash(reinterpret_cast<const uint4 *>(wRow1 + kOff));
        uint4 xv = make_uint4(0, 0, 0, 0);
        if (validRow) xv = LoadBf16As8Half(xRow + kOff);
        fastllm::fp8sm70::Mma(acc0, xv.x, xv.y, w0.x, w0.y);
        fastllm::fp8sm70::Mma(acc0, xv.z, xv.w, w0.z, w0.w);
        fastllm::fp8sm70::Mma(acc1, xv.x, xv.y, w1.x, w1.y);
        fastllm::fp8sm70::Mma(acc1, xv.z, xv.w, w1.z, w1.w);
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 4);
        acc0[i] += __shfl_xor_sync(0xffffffffu, acc0[i], 8);
        acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 4);
        acc1[i] += __shfl_xor_sync(0xffffffffu, acc1[i], 8);
    }

    __shared__ float smem[KWarps][128];
    if (qp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            smem[kWarp][rr * 16 + cc] = acc0[i];
            smem[kWarp][rr * 16 + 8 + cc] = acc1[i];
        }
    }
#endif
    __syncthreads();

    const int totalOut = M * 16;
    for (int idx = tid; idx < totalOut; idx += kThreads) {
        float sum = 0.0f;
#pragma unroll
        for (int kw = 0; kw < KWarps; ++kw) sum += smem[kw][idx];
        const size_t outIdx = size_t(idx >> 4) * N + colBase + (idx & 15);
        if constexpr (std::is_same_v<OutT, half>) Y[outIdx] = __float2half_rn(sum);
        else Y[outIdx] = FastFloatToBf16Rne(sum);
    }
#endif
}

template <int KWarps>
__global__ __launch_bounds__(KWarps * 32)
void ProjectSwigluDenseFp16(const __nv_bfloat16 * __restrict__ X,
                            const half * __restrict__ W,
                            __nv_bfloat16 * __restrict__ Y,
                            int M, int K, int halfN) {
#if (__CUDA_ARCH__ == 700 || __CUDA_ARCH__ == 750 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
    constexpr int kThreads = KWarps * 32;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int kWarp = tid >> 5;
#if __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200
    const int qp = lane & 3;
    const int r = lane >> 2;
#else
    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) | ((lane & 16) >> 2);
#endif

    const int colBase = blockIdx.x * 8;
    const half * __restrict__ wGateRow = W + size_t(colBase + r) * K;
    const half * __restrict__ wUpRow = W + size_t(halfN + colBase + r) * K;
    const bool validRow = (r < M);
    const __nv_bfloat16 * __restrict__ xRow = validRow ? (X + size_t(r) * K) : nullptr;

    const int totalSteps = K >> 5;
    const int perPart = totalSteps / KWarps;
    const int rem = totalSteps % KWarps;
    const int stepBegin = kWarp * perPart + (kWarp < rem ? kWarp : rem);
    const int stepEnd = stepBegin + perPart + (kWarp < rem ? 1 : 0);

#if __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200
    float frag[4] = {};
#pragma unroll 4
    for(int s=stepBegin;s<stepEnd;++s) {
        const int k = s*32 + qp*8;
        const uint4 a = LoadGlobalCsU4DFlash(reinterpret_cast<const uint4 *>(wGateRow+k));
        const uint4 b = LoadGlobalCsU4DFlash(reinterpret_cast<const uint4 *>(wUpRow+k));
        const uint4 x = validRow ? LoadBf16As8Half(xRow+k) : make_uint4(0,0,0,0);
        fastllm::mma16816::mma(frag,a.x,b.x,a.y,b.y,x.x,x.y);
        fastllm::mma16816::mma(frag,a.z,b.z,a.w,b.w,x.z,x.w);
    }
    __shared__ float smemG[KWarps][64], smemU[KWarps][64];
#pragma unroll
    for(int i=0;i<2;i++) {
        const int dst = (qp*2+i)*8+r;
        smemG[kWarp][dst]=frag[i];
        smemU[kWarp][dst]=frag[i+2];
    }
#else
    float accG[8] = {};
    float accU[8] = {};
    int s = stepBegin;
    for (; s + 1 < stepEnd; s += 2) {
        const int kOff0 = (s << 5) + (qp << 3);
        const int kOff1 = ((s + 1) << 5) + (qp << 3);
        const uint4 wg0 = LoadGlobalCsU4DFlash(reinterpret_cast<const uint4 *>(wGateRow + kOff0));
        const uint4 wg1 = LoadGlobalCsU4DFlash(reinterpret_cast<const uint4 *>(wGateRow + kOff1));
        const uint4 wu0 = LoadGlobalCsU4DFlash(reinterpret_cast<const uint4 *>(wUpRow + kOff0));
        const uint4 wu1 = LoadGlobalCsU4DFlash(reinterpret_cast<const uint4 *>(wUpRow + kOff1));
        uint4 x0 = make_uint4(0, 0, 0, 0);
        uint4 x1 = make_uint4(0, 0, 0, 0);
        if (validRow) {
            x0 = LoadBf16As8Half(xRow + kOff0);
            x1 = LoadBf16As8Half(xRow + kOff1);
        }
        fastllm::fp8sm70::Mma(accG, x0.x, x0.y, wg0.x, wg0.y);
        fastllm::fp8sm70::Mma(accG, x0.z, x0.w, wg0.z, wg0.w);
        fastllm::fp8sm70::Mma(accG, x1.x, x1.y, wg1.x, wg1.y);
        fastllm::fp8sm70::Mma(accG, x1.z, x1.w, wg1.z, wg1.w);
        fastllm::fp8sm70::Mma(accU, x0.x, x0.y, wu0.x, wu0.y);
        fastllm::fp8sm70::Mma(accU, x0.z, x0.w, wu0.z, wu0.w);
        fastllm::fp8sm70::Mma(accU, x1.x, x1.y, wu1.x, wu1.y);
        fastllm::fp8sm70::Mma(accU, x1.z, x1.w, wu1.z, wu1.w);
    }
    if (s < stepEnd) {
        const int kOff = (s << 5) + (qp << 3);
        const uint4 wg = LoadGlobalCsU4DFlash(reinterpret_cast<const uint4 *>(wGateRow + kOff));
        const uint4 wu = LoadGlobalCsU4DFlash(reinterpret_cast<const uint4 *>(wUpRow + kOff));
        uint4 xv = make_uint4(0, 0, 0, 0);
        if (validRow) xv = LoadBf16As8Half(xRow + kOff);
        fastllm::fp8sm70::Mma(accG, xv.x, xv.y, wg.x, wg.y);
        fastllm::fp8sm70::Mma(accG, xv.z, xv.w, wg.z, wg.w);
        fastllm::fp8sm70::Mma(accU, xv.x, xv.y, wu.x, wu.y);
        fastllm::fp8sm70::Mma(accU, xv.z, xv.w, wu.z, wu.w);
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        accG[i] += __shfl_xor_sync(0xffffffffu, accG[i], 4);
        accG[i] += __shfl_xor_sync(0xffffffffu, accG[i], 8);
        accU[i] += __shfl_xor_sync(0xffffffffu, accU[i], 4);
        accU[i] += __shfl_xor_sync(0xffffffffu, accU[i], 8);
    }

    __shared__ float smemG[KWarps][64];
    __shared__ float smemU[KWarps][64];
    if (qp == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rr = (i & 2) | ((lane & 16) ? 4 : 0) | (lane & 1);
            const int cc = (i & 1) | (((lane >> 1) & 1) << 1) | ((i >> 2) << 2);
            smemG[kWarp][rr * 8 + cc] = accG[i];
            smemU[kWarp][rr * 8 + cc] = accU[i];
        }
    }
#endif
    __syncthreads();

    const int totalOut = M * 8;
    for (int idx = tid; idx < totalOut; idx += kThreads) {
        float sumG = 0.0f, sumU = 0.0f;
#pragma unroll
        for (int kw = 0; kw < KWarps; ++kw) {
            sumG += smemG[kw][idx];
            sumU += smemU[kw][idx];
        }
        const float gx = FastRoundToBf16Float(sumG);
        const float uy = FastRoundToBf16Float(sumU);
        Y[size_t(idx >> 3) * halfN + colBase + (idx & 7)] =
            FastFloatToBf16Rne((gx / (1.0f + __expf(-gx))) * uy);
    }
#endif
}

inline bool DenseFp16Ready(int device) {
    static constexpr int kMaxDevs = 16;
    static std::atomic<int8_t> cached[kMaxDevs]{};
    if (device < 0 || device >= kMaxDevs) return false;
    const int8_t v = cached[device].load(std::memory_order_acquire);
    if (v != 0) return v > 0;
    const int arch = FastllmCudaRuntimeArch();
    bool ok = arch == 70 || arch == 75 || arch == 89 || arch == 120;
    if (ok) {
        cudaFuncAttributes attr{};
        const auto probe = cudaFuncGetAttributes(&attr, ProjectDenseFp16<1, 4, __nv_bfloat16>);
        if (probe == cudaErrorInvalidDeviceFunction || probe == cudaErrorNoKernelImageForDevice)
            cudaGetLastError();
        ok = probe == cudaSuccess && attr.ptxVersion == arch && attr.binaryVersion == arch;
    }
    cached[device].store(ok ? int8_t(1) : int8_t(-1), std::memory_order_release);
    return ok;
}
#endif
} // namespace fastllm_dflash_linear

bool FastllmCudaDFlashProjectDenseFp16Sm70(const fastllm::Data &x, const fastllm::Data &w,
                                           fastllm::Data &y, bool outputHalf) {
#ifndef USE_ROCM
    using namespace fastllm;
    if (w.dataType == NVFP4_BLOCK_16 && (!outputHalf || x.dataType == FLOAT16))
        return FastllmCudaDFlashNvfp4Sm75(x, w, y);
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || !fastllm_dflash_linear::DenseFp16Ready(device))
        return false;
    if (x.dataDevice != DataDevice::CUDA || x.dataType != BFLOAT16 || x.dims.empty() ||
        !x.cudaData || (uintptr_t(x.cudaData) & 15) != 0 ||
        w.dataDevice != DataDevice::CUDA || w.dataType != FLOAT16 || w.IsRepacked || w.multiDeviceData ||
        w.dims.size() != 2 || !w.cudaData || (uintptr_t(w.cudaData) & 15) != 0 ||
        x.dims.back() != w.dims[1] ||
        x.dataDeviceIds != std::vector<int>{device} || w.dataDeviceIds != std::vector<int>{device} ||
        x.strides.size() != x.dims.size() || w.strides.size() != 2)
        return false;
    const int n = w.dims[0], k = w.dims[1];
    if (n <= 0 || (n % 8) != 0 || k < 128 || (k % 64) != 0 ||
        w.strides[0] != uint64_t(k) || w.strides[1] != 1)
        return false;
    size_t stride = 1;
    for (size_t i = x.dims.size(); i-- > 0;) {
        if (x.strides[i] != stride || x.dims[i] <= 0) return false;
        stride *= size_t(x.dims[i]);
    }
    const size_t rows = stride / size_t(k);
    if (rows < 1 || rows > 32) return false;

    // A packed head still reports FP16 strides. Only dense weights can use this kernel.
    if (qwen4::UseCompactHeadForProjection(w)) return false;

    auto dims = x.dims;
    dims.back() = n;
    y.dataType = outputHalf ? FLOAT16 : BFLOAT16;
    y.UpdateUnitSize();
    y.dataDevice = DataDevice::CUDA;
    y.dataDeviceIds = w.dataDeviceIds;
    y.Resize(dims);
    y.Allocate(false);
    if (!y.cudaData) return false;
    const uintptr_t xp = uintptr_t(x.cudaData), wp = uintptr_t(w.cudaData), yp = uintptr_t(y.cudaData);
    const size_t xBytes = rows * size_t(k) * sizeof(uint16_t);
    const size_t wBytes = size_t(n) * size_t(k) * sizeof(half);
    const size_t yBytes = rows * size_t(n) * sizeof(uint16_t);
    if ((yp < xp + xBytes && xp < yp + yBytes) || (yp < wp + wBytes && wp < yp + yBytes))
        return false;

    const auto *xPtr = static_cast<const __nv_bfloat16 *>(x.cudaData);
    const auto *wPtr = static_cast<const half *>(w.cudaData);
    const int m = int(rows);
    auto launch8 = [&](auto mwTag, auto kwTag) {
        constexpr int MW = decltype(mwTag)::value;
        constexpr int KW = decltype(kwTag)::value;
        if (outputHalf) {
            fastllm_dflash_linear::ProjectDenseFp16<MW, KW, half>
                <<<n / 8, MW * KW * 32, 0, cudaStreamPerThread>>>(
                    xPtr, wPtr, static_cast<half *>(y.cudaData), m, k, n);
        } else {
            fastllm_dflash_linear::ProjectDenseFp16<MW, KW, __nv_bfloat16>
                <<<n / 8, MW * KW * 32, 0, cudaStreamPerThread>>>(
                    xPtr, wPtr, static_cast<__nv_bfloat16 *>(y.cudaData), m, k, n);
        }
    };
    auto launchNT2 = [&](auto kwTag) {
        constexpr int KW = decltype(kwTag)::value;
        if (outputHalf) {
            fastllm_dflash_linear::ProjectDenseFp16NT2<KW, half>
                <<<n / 16, KW * 32, 0, cudaStreamPerThread>>>(
                    xPtr, wPtr, static_cast<half *>(y.cudaData), m, k, n);
        } else {
            fastllm_dflash_linear::ProjectDenseFp16NT2<KW, __nv_bfloat16>
                <<<n / 16, KW * 32, 0, cudaStreamPerThread>>>(
                    xPtr, wPtr, static_cast<__nv_bfloat16 *>(y.cudaData), m, k, n);
        }
    };
    if (m <= 8) {
        if ((n % 16) == 0 && n >= 4096) {
            if (k >= 256) launchNT2(std::integral_constant<int, 8>{});
            else launchNT2(std::integral_constant<int, 4>{});
        } else if (n <= 1024 && k >= 256) {
            launch8(std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{});
        } else {
            launch8(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
        }
    } else if (m <= 16) {
        launch8(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
    } else if (m <= 24) {
        launch8(std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{});
    } else {
        launch8(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
    }
    checkCudaErrors("DFlash dense FP16 projection", cudaGetLastError());
    return true;
#else
    (void)x; (void)w; (void)y; (void)outputHalf;
    return false;
#endif
}

bool FastllmCudaDFlashProjectSwigluDenseFp16Sm70(const fastllm::Data &x, const fastllm::Data &w,
                                                 fastllm::Data &y) {
#ifndef USE_ROCM
    using namespace fastllm;
    if (w.dataType == NVFP4_BLOCK_16) return FastllmCudaDFlashNvfp4SwigluSm75(x, w, y);
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || !fastllm_dflash_linear::DenseFp16Ready(device))
        return false;
    if (x.dataDevice != DataDevice::CUDA || x.dataType != BFLOAT16 || x.dims.empty() ||
        !x.cudaData || (uintptr_t(x.cudaData) & 15) != 0 ||
        w.dataDevice != DataDevice::CUDA || w.dataType != FLOAT16 || w.IsRepacked || w.multiDeviceData ||
        w.dims.size() != 2 || !w.cudaData || (uintptr_t(w.cudaData) & 15) != 0 ||
        x.dims.back() != w.dims[1] ||
        x.dataDeviceIds != std::vector<int>{device} || w.dataDeviceIds != std::vector<int>{device} ||
        x.strides.size() != x.dims.size() || w.strides.size() != 2)
        return false;
    const int n = w.dims[0], k = w.dims[1];
    if (n <= 0 || (n % 16) != 0 || k < 128 || (k % 64) != 0 ||
        w.strides[0] != uint64_t(k) || w.strides[1] != 1)
        return false;
    size_t stride = 1;
    for (size_t i = x.dims.size(); i-- > 0;) {
        if (x.strides[i] != stride || x.dims[i] <= 0) return false;
        stride *= size_t(x.dims[i]);
    }
    const size_t rows = stride / size_t(k);
    if (rows < 1 || rows > 8) return false;

    const int halfN = n / 2;
    auto dims = x.dims;
    dims.back() = halfN;
    y.dataType = BFLOAT16;
    y.UpdateUnitSize();
    y.dataDevice = DataDevice::CUDA;
    y.dataDeviceIds = w.dataDeviceIds;
    y.Resize(dims);
    y.Allocate(false);
    if (!y.cudaData) return false;
    const uintptr_t xp = uintptr_t(x.cudaData), wp = uintptr_t(w.cudaData), yp = uintptr_t(y.cudaData);
    const size_t xBytes = rows * size_t(k) * sizeof(uint16_t);
    const size_t wBytes = size_t(n) * size_t(k) * sizeof(half);
    const size_t yBytes = rows * size_t(halfN) * sizeof(uint16_t);
    if ((yp < xp + xBytes && xp < yp + yBytes) || (yp < wp + wBytes && wp < yp + yBytes))
        return false;

    const auto *xPtr = static_cast<const __nv_bfloat16 *>(x.cudaData);
    const auto *wPtr = static_cast<const half *>(w.cudaData);
    auto *yPtr = static_cast<__nv_bfloat16 *>(y.cudaData);
    if (k >= 256) {
        fastllm_dflash_linear::ProjectSwigluDenseFp16<8><<<halfN / 8, 256, 0, cudaStreamPerThread>>>(
            xPtr, wPtr, yPtr, int(rows), k, halfN);
    } else {
        fastllm_dflash_linear::ProjectSwigluDenseFp16<4><<<halfN / 8, 128, 0, cudaStreamPerThread>>>(
            xPtr, wPtr, yPtr, int(rows), k, halfN);
    }
    checkCudaErrors("DFlash dense FP16 fused projection swiglu", cudaGetLastError());
    return true;
#else
    (void)x; (void)w; (void)y;
    return false;
#endif
}
