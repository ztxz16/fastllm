// Block-128 FP8 projections with FP32 HC / expert workspaces and an FP16 prefill branch:
// - HC HyperConnection (TryFastllmCudaFp8HyperRead, TryFastllmCudaFp8HyperMix)
// - Shared Expert FP8 (TryFastllmCudaFp8SharedExpert, TryFastllmCudaFp8SharedExpertPrefill)
#include "devices/cuda/fastllm-fp8-fused.h"
#include "devices/cuda/fastllm-cuda-device-scope.h"
#include "devices/cuda/qwen4-fusion-backend.h"
#include "fastllm-fp8-float-tile.cuh"
#include "sm75-linear.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <memory>
#include <type_traits>

namespace fastllm {
namespace {

using namespace fastllm::fp8_fused;

__device__ __forceinline__ float2 Bf16x2ToFloat2(uint32_t raw) {
    return make_float2(
        __uint_as_float((raw & 0xFFFFu) << 16),
        __uint_as_float(raw & 0xFFFF0000u));
}

// Portable SM75+ FP8 HyperConnection (HyperRead & HyperMix)

// Stage 1: Optional FP32 residual update (r = input + prevInj * block) +
// grouped RMSNorm. Down, injection and the weighted mix consume the same FP32 values.
// 1 CTA = 1 (row, stream), 256 threads. Supports arbitrary stream width N % 4 == 0.
template <bool HasBlock, int BlockType> // BlockType: 0=FP32, 1=FP16, 2=BF16
__global__ __launch_bounds__(256)
void Fp8HcCombineNormKernel(
    const float *rIn,
    const void *__restrict__ block,
    const float *__restrict__ prevInj,
    const float *__restrict__ normW,
    float *rOut,
    float *__restrict__ normF,
    int rows, int groups, int width, float eps)
{
    const int row = blockIdx.x / groups;
    const int stream = blockIdx.x - row * groups;
    if (row >= rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D = groups * width;
    const size_t rBase = size_t(row) * D + size_t(stream) * width;
    const float gate = HasBlock ? prevInj[size_t(row) * groups + stream] : 0.0f;

    float sumSq = 0.0f;
    const int width4 = width >> 2;
    const float4 *rIn4 = reinterpret_cast<const float4 *>(rIn + rBase);
    float4 *rOut4 = HasBlock ? reinterpret_cast<float4 *>(rOut + rBase) : nullptr;
    float4 *normF4 = reinterpret_cast<float4 *>(normF + rBase);

    for (int i4 = tid; i4 < width4; i4 += 256) {
        float4 v = rIn4[i4];
        if constexpr (HasBlock) {
            if constexpr (BlockType == 0) {
                const float4 b = __ldg(reinterpret_cast<const float4 *>(
                    static_cast<const float *>(block) + size_t(row) * width) + i4);
                v.x = fmaf(b.x, gate, v.x);
                v.y = fmaf(b.y, gate, v.y);
                v.z = fmaf(b.z, gate, v.z);
                v.w = fmaf(b.w, gate, v.w);
            } else if constexpr (BlockType == 1) {
                const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(
                    static_cast<const half *>(block) + size_t(row) * width) + i4);
                const float2 b0 = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
                const float2 b1 = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
                v.x = fmaf(b0.x, gate, v.x);
                v.y = fmaf(b0.y, gate, v.y);
                v.z = fmaf(b1.x, gate, v.z);
                v.w = fmaf(b1.y, gate, v.w);
            } else {
                const uint2 raw = __ldg(reinterpret_cast<const uint2 *>(
                    static_cast<const __nv_bfloat16 *>(block) + size_t(row) * width) + i4);
                const float2 b0 = Bf16x2ToFloat2(raw.x);
                const float2 b1 = Bf16x2ToFloat2(raw.y);
                v.x = fmaf(b0.x, gate, v.x);
                v.y = fmaf(b0.y, gate, v.y);
                v.z = fmaf(b1.x, gate, v.z);
                v.w = fmaf(b1.y, gate, v.w);
            }
            rOut4[i4] = v;
        }
        // Temporarily cache updated residual into normF if HasBlock & in-place, or keep in L2.
        normF4[i4] = v;
        sumSq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sumSq))));
    }

    __shared__ float sWarp[8], sScale;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sumSq += __shfl_xor_sync(0xffffffffu, sumSq, o);
    if (lane == 0) sWarp[warp] = sumSq;
    __syncthreads();
    if (tid == 0) {
        const float tot = ((sWarp[0] + sWarp[1]) + (sWarp[2] + sWarp[3])) +
                          ((sWarp[4] + sWarp[5]) + (sWarp[6] + sWarp[7]));
        sScale = rsqrtf(tot / static_cast<float>(width) + eps);
    }
    __syncthreads();

    const float sc = sScale;
    const float4 *nw4 = reinterpret_cast<const float4 *>(normW + size_t(stream) * width);
    for (int i4 = tid; i4 < width4; i4 += 256) {
        const float4 v = normF4[i4];
        const float4 nw = __ldg(nw4 + i4);
        const float4 nf{v.x * sc * nw.x, v.y * sc * nw.y, v.z * sc * nw.z, v.w * sc * nw.w};
        normF4[i4] = nf;
    }
}

// Fast specialized Stage 1 for width == 2048 (8 elems/thread in registers, zero round-trip through normF!).
template <bool HasBlock, int BlockType, bool Pack = false>
__global__ __launch_bounds__(256, 2)
void Fp8HcCombineNorm2048Kernel(
    const float4 *rIn,
    const void *__restrict__ block,
    const float *__restrict__ prevInj,
    const float4 *__restrict__ normW,
    float4 *rOut,
    float4 *__restrict__ normF,
    int rows, int groups, float eps, FloatTile *packed)
{
    constexpr int F4_PER_STREAM = 512; // 2048 / 4
    constexpr int U4_PER_STREAM = 256; // 2048 / 8
    const int row = blockIdx.x / groups;
    const int stream = blockIdx.x - row * groups;
    if (row >= rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t rBase = (size_t(row) * groups + stream) * F4_PER_STREAM;
    const int fIdx0 = tid * 2;
    const int fIdx1 = fIdx0 + 1;

    float4 v0 = rIn[rBase + fIdx0];
    float4 v1 = rIn[rBase + fIdx1];
    if constexpr (HasBlock) {
        const float gate = prevInj[size_t(row) * groups + stream];
        if constexpr (BlockType == 0) {
            const size_t bBase = size_t(row) * F4_PER_STREAM;
            const float4 b0 = __ldg(static_cast<const float4 *>(block) + bBase + fIdx0);
            const float4 b1 = __ldg(static_cast<const float4 *>(block) + bBase + fIdx1);
            v0.x = fmaf(b0.x, gate, v0.x); v0.y = fmaf(b0.y, gate, v0.y);
            v0.z = fmaf(b0.z, gate, v0.z); v0.w = fmaf(b0.w, gate, v0.w);
            v1.x = fmaf(b1.x, gate, v1.x); v1.y = fmaf(b1.y, gate, v1.y);
            v1.z = fmaf(b1.z, gate, v1.z); v1.w = fmaf(b1.w, gate, v1.w);
        } else if constexpr (BlockType == 1) {
            const size_t bBase = size_t(row) * U4_PER_STREAM;
            const uint4 raw = __ldg(static_cast<const uint4 *>(block) + bBase + tid);
            const float2 b0 = __half22float2(*reinterpret_cast<const half2 *>(&raw.x));
            const float2 b1 = __half22float2(*reinterpret_cast<const half2 *>(&raw.y));
            const float2 b2 = __half22float2(*reinterpret_cast<const half2 *>(&raw.z));
            const float2 b3 = __half22float2(*reinterpret_cast<const half2 *>(&raw.w));
            v0.x = fmaf(b0.x, gate, v0.x); v0.y = fmaf(b0.y, gate, v0.y);
            v0.z = fmaf(b1.x, gate, v0.z); v0.w = fmaf(b1.y, gate, v0.w);
            v1.x = fmaf(b2.x, gate, v1.x); v1.y = fmaf(b2.y, gate, v1.y);
            v1.z = fmaf(b3.x, gate, v1.z); v1.w = fmaf(b3.y, gate, v1.w);
        } else {
            const size_t bBase = size_t(row) * U4_PER_STREAM;
            const uint4 raw = __ldg(static_cast<const uint4 *>(block) + bBase + tid);
            const float2 b0 = Bf16x2ToFloat2(raw.x);
            const float2 b1 = Bf16x2ToFloat2(raw.y);
            const float2 b2 = Bf16x2ToFloat2(raw.z);
            const float2 b3 = Bf16x2ToFloat2(raw.w);
            v0.x = fmaf(b0.x, gate, v0.x); v0.y = fmaf(b0.y, gate, v0.y);
            v0.z = fmaf(b1.x, gate, v0.z); v0.w = fmaf(b1.y, gate, v0.w);
            v1.x = fmaf(b2.x, gate, v1.x); v1.y = fmaf(b2.y, gate, v1.y);
            v1.z = fmaf(b3.x, gate, v1.z); v1.w = fmaf(b3.y, gate, v1.w);
        }
        rOut[rBase + fIdx0] = v0;
        rOut[rBase + fIdx1] = v1;
    }

    float sum = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, 0.0f))));
    sum = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, sum))));
    __shared__ float sWarp[8], sScale;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) sWarp[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        const float tot = ((sWarp[0] + sWarp[1]) + (sWarp[2] + sWarp[3])) +
                          ((sWarp[4] + sWarp[5]) + (sWarp[6] + sWarp[7]));
        sScale = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    const float sc = sScale;
    const int wBase = stream * F4_PER_STREAM;
    const float4 nw0 = __ldg(normW + wBase + fIdx0);
    const float4 nw1 = __ldg(normW + wBase + fIdx1);
    const float4 nf0{v0.x * sc * nw0.x, v0.y * sc * nw0.y, v0.z * sc * nw0.z, v0.w * sc * nw0.w};
    const float4 nf1{v1.x * sc * nw1.x, v1.y * sc * nw1.y, v1.z * sc * nw1.z, v1.w * sc * nw1.w};
    normF[rBase + fIdx0] = nf0;
    normF[rBase + fIdx1] = nf1;
    if constexpr (Pack) {
        __shared__ float4 normalized[F4_PER_STREAM];
        normalized[fIdx0] = nf0;
        normalized[fIdx1] = nf1;
        __syncthreads();
        FloatTile *rowTiles = packed + (size_t(row / 8) * groups + stream) * 16;
        PackFloatFragment<false>(rowTiles[warp], normalized[tid], row % 8);
        PackFloatFragment<false>(rowTiles[warp + 8], normalized[tid + 256], row % 8);
    }

}

// Split a long down projection across four warps. Each FP8 load is shared by
// up to four query rows, including in short verification batches.
template<int Rows, bool Marlin>
__global__ void Fp8HcDownInject(const float *normalized, FloatProjectionWeight down,
        FloatProjectionWeight inject, float *lowRank, float *injection, int groups, int count) {
    const int col = blockIdx.x, row = blockIdx.y * Rows;
    const int warp = threadIdx.x / 32;
    const int valid = min(Rows, count - row);
    const bool isDown = col < down.columns;
    const float *x = normalized + size_t(row) * down.inner;
    float sum[Rows]{};
    if (isDown) FloatWarpProjection<Rows, Marlin>(down, x, col, valid, sum, warp, 4);
    else FloatWarpProjection<Rows, false>(inject, x, col - down.columns, valid, sum, warp, 4);
    __shared__ float partial[4][Rows];
    if ((threadIdx.x & 31) == 0) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) partial[warp][r] = sum[r];
    }
    __syncthreads();
    const int r = threadIdx.x;
    if (r < valid) {
        const float z = ((partial[0][r] + partial[1][r]) + (partial[2][r] + partial[3][r])) / groups;
        const float gate = 1.f / (1.f + expf(-z));
        if (isDown) lowRank[size_t(row + r) * down.columns + col] = z * gate;
        else injection[size_t(row + r) * groups + col - down.columns] = 2.f * gate;
    }
}

template<int Rows, typename Out, bool Marlin>
__global__ void Fp8HcUpMix(const float *normalized, const float *lowRank, FloatProjectionWeight up,
                            Out *mixed, int width, int count) {
    const int ch = blockIdx.x, row = blockIdx.y * Rows, group = threadIdx.x / 32;
    const int valid = min(Rows, count - row);
    const int col = group * width + ch;
    float logits[Rows]{};
    FloatWarpProjection<Rows, Marlin>(up, lowRank + size_t(row) * up.inner, col, valid, logits);
    __shared__ float terms[4][Rows];
    if ((threadIdx.x & 31) == 0) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (r < valid) terms[group][r] = normalized[size_t(row + r) * up.columns + col] *
                (1.f / (1.f + expf(-logits[r])));
        }
    }
    __syncthreads();
    const int r = threadIdx.x;
    if (r < valid) {
        const float result = (terms[0][r] + terms[1][r]) + (terms[2][r] + terms[3][r]);
        mixed[size_t(row + r) * width + ch] = static_cast<Out>(result * 0.25f);
    }
}

// The last reduction produces both the FP32 low-rank state and the exact
// operand fragments consumed by the up projection.
template<bool UpMarlin, bool Sm75Verify = false>
__global__ void FinishFloatHcDown(const float *parts, float *low, FloatTile *tiles,
        float *injection, int rows, int rank, int groups, int splits,
        const uint32_t *up = nullptr) {
    if constexpr (Sm75Verify) {
        // Only 12 CTAs finish the 8x256 result. Fetch the following 2 MiB
        // projection into L2 with independent CTAs while the SiLU runs.
        if (blockIdx.x >= 3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
            const int line = (blockIdx.y * 32 + blockIdx.x - 3) * 64 + threadIdx.x;
#pragma unroll
            for (int i = line; i < 16384; i += 8192)
                asm volatile("prefetch.global.L2 [%0];" :: "l"(up + i * 32));
#endif
            return;
        }
        rows = 8;
        rank = 256;
        groups = 4;
        splits = 8;
    }
    const int kb = blockIdx.x, rb = blockIdx.y * 2;
    if (kb == rank / 128) {
        const int r = rb + threadIdx.x / groups, g = threadIdx.x % groups;
        if (threadIdx.x >= 2 * groups || r >= rows) return;
        const float *p = parts + size_t(splits) * rows * rank;
        float total = 0.f;
        for (int s = 0; s < splits; ++s) total += p[(size_t(s) * rows + r) * groups + g];
        injection[size_t(r) * groups + g] = 2.f / (1.f + expf(-total / groups));
        return;
    }
    const int r = rb + threadIdx.x / 32, c = kb * 128 + threadIdx.x % 32 * 4;
    const size_t offset = size_t(min(r, rows - 1)) * rank + c;
    float4 v{};
    for (int s = 0; s < splits; ++s) {
        const float4 a = __ldg(reinterpret_cast<const float4 *>(parts + size_t(s) * rows * rank + offset));
        v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
    }
    auto activate = [groups](float t) {
        const float z = t / groups;
        return z / (1.f + expf(-z));
    };
    v = {activate(v.x), activate(v.y), activate(v.z), activate(v.w)};
    if (r < rows) *reinterpret_cast<float4 *>(low + offset) = v;
    PackFloatFragment<UpMarlin>(tiles[size_t(rb / 8) * (rank / 128) + kb], v, r % 8);
}

template<typename Out, bool Marlin, int RowTiles = 1>
__global__ void FloatTileHcMix(const float *norm, const float *low, const FloatTile *tiles,
        FloatProjectionWeight up, Out *mixed, int rows, int width) {
    const int group = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int rb = blockIdx.y * RowTiles * 8, cb = blockIdx.x * 16, blocks = up.inner / 128;
    float sum[RowTiles][4]{};
    for (int kb = 0; kb < blocks; ++kb) {
        const auto *firstTile = tiles + size_t(blockIdx.y) * RowTiles * blocks + kb;
        FloatTileDotRows<RowTiles, Marlin>(up, low, firstTile, rb, group * width + cb, kb, rows, sum);
    }
    __shared__ float term[RowTiles][4][8][16];
    const int r = lane % 4 * 2, c = lane / 4;
#pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int rr = r + v % 2, cc = c + v / 2 * 8;
            if (rb + rt * 8 + rr < rows && cb + cc < width)
                term[rt][group][rr][cc] = norm[size_t(rb + rt * 8 + rr) * up.columns + group * width + cb + cc] /
                                       (1.f + expf(-sum[rt][v]));
        }
    }
    __syncthreads();
    const int rr = threadIdx.x / 16, cc = threadIdx.x % 16;
#pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt) {
        if (rb + rt * 8 + rr < rows && cb + cc < width)
            mixed[size_t(rb + rt * 8 + rr) * width + cb + cc] = static_cast<Out>(0.25f *
                    ((term[rt][0][rr][cc] + term[rt][1][rr][cc]) + (term[rt][2][rr][cc] + term[rt][3][rr][cc])));
    }
}

// Eight verifier rows, four channels and two 128-wide K blocks. Assign a
// warp to each (channel, K block) so both halves of the FP32 projection
// can read concurrently. Keep the three-plane input and outlier correction.
template<typename Out>
__global__ void Sm75HcMix8(const float *norm, const float *low, const FloatTile *tiles,
                           FloatProjectionWeight up, Out *mixed) {
    const int lane = threadIdx.x % 32;
    const int kb = threadIdx.x / 128;
    const int channel = threadIdx.x / 32 % 4;
    const int first = blockIdx.x * 16;
    float sum[1][4]{};
    up.inner = 256;
    up.columns = 8192;
    FloatTileDotRows<1, false>(up, low, tiles + kb, 0, channel * 2048 + first, kb, 8, sum);

    __shared__ float4 parts[2][128];
    parts[kb][threadIdx.x % 128] = make_float4(sum[0][0], sum[0][1], sum[0][2], sum[0][3]);
    __syncthreads();

    const int j = threadIdx.x / 32 % 4;
    const int row = lane % 4 * 2 + j % 2;
    const int col = first + lane / 4 + j / 2 * 8;
    float term[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int group = kb * 2 + i;
        const int idx = group * 32 + lane;
        const float a = reinterpret_cast<const float *>(&parts[0][idx])[j] +
                        reinterpret_cast<const float *>(&parts[1][idx])[j];
        term[i] = norm[row * 8192 + group * 2048 + col] / (1.f + expf(-a));
    }
    __shared__ float partial[128];
    if (kb) partial[threadIdx.x % 128] = term[0] + term[1];
    __syncthreads();
    if (!kb) mixed[row * 2048 + col] = static_cast<Out>(0.25f * ((term[0] + term[1]) + partial[threadIdx.x]));
}

static bool RunFp8HcPipeline(
    const Data &input, const Data *block, const Data *previousInjection,
    const Data *norm, Data &down, Data &up, Data *inject,
    Data *residual, Data &mixed, Data *injection,
    DataType mixedType, int groups, float eps)
{
    if (groups != 4 || input.dataDevice != DataDevice::CUDA || input.dataType != DataType::FLOAT32 ||
        input.dataDeviceIds.size() != 1 || input.dims.empty() ||
        (mixedType != DataType::FLOAT32 && mixedType != DataType::FLOAT16) ||
        bool(inject) != bool(injection) ||
        bool(block) != bool(previousInjection) || bool(block) != bool(residual) ||
        !std::isfinite(eps) || eps < 0.0f) {
        return false;
    }
    if (block && !norm) return false;

    const int device = input.dataDeviceIds.front();
    CudaDeviceScope guard(input.dataDeviceIds);
    if (!Fp8FusedImageSupports()) return false;
    if (device != FastllmCudaGetDevice() || !cuda::low_latency::DenseData(input, device)) {
        return false;
    }

    const int D = input.dims.back();
    if (D < 128 || (D % 128) != 0 || (D % groups) != 0) return false;
    const int width = D / groups;
    if ((width % 16) != 0 || (width % 4) != 0) return false;
    const uint64_t rows64 = input.Count(0) / D;
    if (rows64 == 0 || rows64 > INT_MAX) return false;
    const int rows = static_cast<int>(rows64);

    if (down.dims.size() != 2 || up.dims.size() != 2) return false;
    const int rank = down.dims[0];
    if (rank < 128 || (rank % 128) != 0 || down.dims[1] != D ||
        up.dims != std::vector<int>({D, rank})) {
        return false;
    }
    if (inject && inject->dims != std::vector<int>({groups, D})) return false;
    if (norm && (!cuda::low_latency::DenseData(*norm, device) ||
                 norm->dataType != DataType::FLOAT32 ||
                 norm->Count(0) != uint64_t(D))) {
        return false;
    }

    bool downMarlin = false, upMarlin = false, injMarlin = false;
    if (!ValidBlock128Fp8Weight(down, device, D, rank, downMarlin) ||
        !ValidBlock128Fp8Weight(up, device, rank, D, upMarlin)) {
        return false;
    }
    if (inject) {
        if (!ValidBlock128Fp8Weight(*inject, device, D, groups, injMarlin) || injMarlin) {
            return false;
        }
    }

    int blockType = 0;
    if (block) {
        if (block->dataType == DataType::FLOAT32) blockType = 0;
        else if (block->dataType == DataType::FLOAT16) blockType = 1;
        else if (block->dataType == DataType::BFLOAT16) blockType = 2;
        else return false;
        if (!cuda::low_latency::DenseData(*block, device) || block->Count(0) != uint64_t(rows) * width ||
            previousInjection->dataType != DataType::FLOAT32 ||
            !cuda::low_latency::DenseData(*previousInjection, device) ||
            previousInjection->Count(0) != uint64_t(rows) * groups) {
            return false;
        }
    }

    // Validate aliasing before preparing outputs. Allow exact in-place residual == input.
    const bool inPlaceResidual = (residual && residual->cudaData && residual->cudaData == input.cudaData &&
                                  residual->dataType == DataType::FLOAT32 && residual->dims == input.dims);
    for (const Data *read : std::initializer_list<const Data *>{&input, block, previousInjection, norm, &down, &up, inject}) {
        if (!read) continue;
        if (cuda::low_latency::DataOverlap(mixed, *read)) return false;
        if (injection && cuda::low_latency::DataOverlap(*injection, *read)) return false;
        if (residual && !(inPlaceResidual && read == &input) &&
            cuda::low_latency::DataOverlap(*residual, *read)) {
            return false;
        }
    }
    if ((injection && cuda::low_latency::DataOverlap(*injection, mixed)) ||
        (residual && cuda::low_latency::DataOverlap(*residual, mixed)) ||
        (injection && residual && cuda::low_latency::DataOverlap(*injection, *residual))) {
        return false;
    }

    const float *downScales = FastllmCudaBlockFp8Scales(down);
    const float *upScales = FastllmCudaBlockFp8Scales(up);
    const float *injScales = inject ? FastllmCudaBlockFp8Scales(*inject) : nullptr;
    if (!downScales || !upScales || (inject && !injScales)) return false;

    auto mixedDims = input.dims;
    mixedDims.back() = width;
    if (!qwen4::PrepareOutput(mixed, mixedType, mixedDims, device)) return false;
    if (residual && !inPlaceResidual && !qwen4::PrepareOutput(*residual, DataType::FLOAT32, input.dims, device)) {
        return false;
    }
    if (injection) {
        auto injDims = input.dims;
        injDims.back() = groups;
        if (!qwen4::PrepareOutput(*injection, DataType::FLOAT32, injDims, device)) return false;
    }
    if (residual && !AlignedBytes(residual->cudaData, 16)) return false;

    const int tileRows = std::min(rows, 256);
    const size_t normCount = norm ? size_t(tileRows) * D : 0;
    void *scratch = nullptr;
    if (FastllmCudaTryMalloc(&scratch, (normCount + size_t(tileRows) * rank) * sizeof(float)) !=
        FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
    std::unique_ptr<void, decltype(&FastllmCudaFree)> lease(scratch, FastllmCudaFree);
    auto *normFPtr = static_cast<float *>(scratch);
    float *lowRank = normFPtr + normCount;
    const auto downWeight = FloatWeight(down, downScales);
    const auto upWeight = FloatWeight(up, upScales);
    const auto injectWeight = inject ? FloatWeight(*inject, injScales) : FloatProjectionWeight{};
    const bool sm75Verify = rows == 8 && width == 2048 && rank == 256 && inject &&
        !downMarlin && !upMarlin && FastllmCudaRuntimeArch() == 75 && FastllmCudaGraphIsCapturingFast();
    const int splits = (rows <= 32 && D >= 2048) ? 8 : 1;
    const size_t packedBytes = FloatTileCount(tileRows, std::max(D, rank)) * sizeof(FloatTile);
    void *tcScratch = nullptr;
    const size_t partCols = size_t(rank) + (inject ? groups : 0);
    if (rows >= 2 && size_t(tileRows) * partCols <= (SIZE_MAX - packedBytes) / (splits * sizeof(float)))
        FastllmCudaTryMalloc(&tcScratch, packedBytes + size_t(splits) * tileRows * partCols * sizeof(float));
    std::unique_ptr<void, decltype(&FastllmCudaFree)> tcLease(tcScratch, FastllmCudaFree);
    cudaStream_t stream = cudaStreamPerThread;
    for (int first = 0; first < rows; first += tileRows) {
        const int cnt = std::min(tileRows, rows - first);
        const float *inTile = static_cast<const float *>(input.cudaData) + size_t(first) * D;
        const float *normTileF = norm ? normFPtr : inTile;

        const bool packNorm = norm && tcScratch && !downMarlin && width == 2048 && cnt % 8 == 0;
        if (norm) {
            float *resTile = residual ? (static_cast<float *>(residual->cudaData) + size_t(first) * D) : nullptr;
            const void *blkTile = nullptr;
            if (block) {
                const size_t elemSz = (blockType == 0) ? 4 : 2;
                blkTile = static_cast<const uint8_t *>(block->cudaData) + size_t(first) * width * elemSz;
            }
            const float *prevInjTile = previousInjection
                ? (static_cast<const float *>(previousInjection->cudaData) + size_t(first) * groups) : nullptr;
            auto launchStage1 = [&](auto hasBlkTag, auto blkTypeTag) {
                constexpr bool HB = decltype(hasBlkTag)::value;
                constexpr int BT = decltype(blkTypeTag)::value;
                if (width == 2048) {
                    auto launchNorm = [&](auto pack) {
                        Fp8HcCombineNorm2048Kernel<HB, BT, decltype(pack)::value><<<dim3(cnt * groups), 256, 0, stream>>>(
                            reinterpret_cast<const float4 *>(inTile), blkTile, prevInjTile,
                            reinterpret_cast<const float4 *>(norm->cudaData), reinterpret_cast<float4 *>(resTile),
                            reinterpret_cast<float4 *>(normFPtr), cnt, groups, eps, static_cast<FloatTile *>(tcScratch));
                    };
                    if (packNorm) launchNorm(std::true_type{});
                    else launchNorm(std::false_type{});
                } else {
                    Fp8HcCombineNormKernel<HB, BT><<<dim3(cnt * groups), 256, 0, stream>>>(
                        inTile, blkTile, prevInjTile, static_cast<const float *>(norm->cudaData),
                        resTile, normFPtr, cnt, groups, width, eps);
                }
            };
            if (!block) launchStage1(std::false_type{}, std::integral_constant<int, 0>{});
            else if (blockType == 0) launchStage1(std::true_type{}, std::integral_constant<int, 0>{});
            else if (blockType == 1) launchStage1(std::true_type{}, std::integral_constant<int, 1>{});
            else launchStage1(std::true_type{}, std::integral_constant<int, 2>{});
        }
        float *injTile = injection ? static_cast<float *>(injection->cudaData) + size_t(first) * groups : nullptr;
        if (tcScratch) {
            auto *tiles = static_cast<FloatTile *>(tcScratch);
            auto *parts = reinterpret_cast<float *>(static_cast<char *>(tcScratch) + packedBytes);
            if (!packNorm) PackFloatInput(normTileF, tiles, cnt, D, downMarlin);
            const bool pairTiles = cnt == 32 && rank == 256 && width == 2048 && FastllmCudaRuntimeArch() == 75;
            if (inject) {
                auto project = [&](auto tag) {
                    auto run = [&](auto warpCount, auto tileCount) {
                        constexpr int kWarps = decltype(warpCount)::value;
                        constexpr int rowTiles = decltype(tileCount)::value;
                        const dim3 grid(rank / 16 + 1, (cnt + 8 * rowTiles - 1) / (8 * rowTiles), splits);
                        FloatTileLinear<decltype(tag)::value, false, true, kWarps, rowTiles><<<grid, kWarps * 32, 0, stream>>>(
                            normTileF, tiles, downWeight, parts, nullptr, nullptr, cnt, injectWeight);
                    };
                    if (cnt <= 8 && D >= 8192 && rank <= 256) run(std::integral_constant<int, 8>{}, std::integral_constant<int, 1>{});
                    else if (pairTiles && !decltype(tag)::value) run(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
                    else run(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
                };
                if (downMarlin) project(std::true_type{});
                else project(std::false_type{});
            } else {
                LaunchFloatTileLinear(normTileF, tiles, downWeight, downMarlin, parts, cnt, nullptr, splits);
            }
            auto launchMix = [&](auto *base, auto tag) {
                if (sm75Verify) {
                    FinishFloatHcDown<false, true><<<dim3(3 + 32, 4), 64, 0, stream>>>(
                        parts, lowRank, tiles, injTile, cnt, rank, groups, splits, upWeight.words);
                    Sm75HcMix8<<<128, 256, 0, stream>>>(normTileF, lowRank, tiles, upWeight, base);
                    return;
                }
                FinishFloatHcDown<decltype(tag)::value>
                    <<<dim3(rank / 128 + (inject ? 1 : 0), 4 * ((cnt + 7) / 8)), 64, 0, stream>>>(
                        parts, lowRank, tiles, injTile, cnt, rank, groups, splits);
                auto run = [&](auto tileCount) {
                    constexpr int rowTiles = decltype(tileCount)::value;
                    const dim3 grid((width + 15) / 16, (cnt + 8 * rowTiles - 1) / (8 * rowTiles));
                    FloatTileHcMix<std::remove_pointer_t<decltype(base)>, decltype(tag)::value, rowTiles>
                        <<<grid, 128, 0, stream>>>(normTileF, lowRank, tiles, upWeight,
                                                  base + size_t(first) * width, cnt, width);
                };
                if (pairTiles && !decltype(tag)::value) run(std::integral_constant<int, 2>{});
                else run(std::integral_constant<int, 1>{});
            };
            auto mix = [&](auto tag) {
                if (mixedType == FLOAT16) launchMix(static_cast<half *>(mixed.cudaData), tag);
                else launchMix(static_cast<float *>(mixed.cudaData), tag);
            };
            if (upMarlin) mix(std::true_type{});
            else mix(std::false_type{});
            continue;
        }
        auto project = [&](auto rowTag) {
            constexpr int R = decltype(rowTag)::value;
            const int tiles = (cnt + R - 1) / R;
            const dim3 downGrid(rank + (inject ? groups : 0), tiles);
            auto launchDown = [&](auto tag) {
                Fp8HcDownInject<R, decltype(tag)::value><<<downGrid, 128, 0, stream>>>(
                    normTileF, downWeight, injectWeight, lowRank, injTile, groups, cnt);
            };
            if (downMarlin) launchDown(std::true_type{});
            else launchDown(std::false_type{});
            auto launchUp = [&](auto *out, auto tag) {
                Fp8HcUpMix<R, std::remove_pointer_t<decltype(out)>, decltype(tag)::value>
                    <<<dim3(width, tiles), 128, 0, stream>>>(normTileF, lowRank, upWeight,
                        out + size_t(first) * width, width, cnt);
            };
            auto dispatchUp = [&](auto tag) {
                if (mixedType == FLOAT16) launchUp(static_cast<half *>(mixed.cudaData), tag);
                else launchUp(static_cast<float *>(mixed.cudaData), tag);
            };
            if (upMarlin) dispatchUp(std::true_type{});
            else dispatchUp(std::false_type{});
        };
        if (cnt == 1) project(std::integral_constant<int, 1>{});
        else project(std::integral_constant<int, 4>{});
    }

    return cudaGetLastError() == cudaSuccess;
}

// Portable SM75+ FP8 Shared Expert (Decode/Verify & Prefill)

// Packed 8-Gate + 8-Up MMA kernel:
// - Top 8 rows (0..7) of m16n8 compute gate[baseCol..baseCol+7]
// - Bottom 8 rows (8..15) of m16n8 compute up[baseCol..baseCol+7]
// Each lane receives BOTH gate (v.x, v.y) and up (v.z, v.w) in registers and fuses
// SwiGLU(gate, up) -> FP16 hidden directly with ZERO gateUp global round-trip!
template <int KW, int MTiles>
__global__ __launch_bounds__(KW * 32, 2)
void Fp8SharedGateUpSwigluKernel(
    const half *__restrict__ x,
    const uint8_t *__restrict__ gateUpW, const float *__restrict__ gateUpScales, int gateUpBlockK,
    half *__restrict__ hiddenOut,
    int rows, int width, int inter)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int rowBase = blockIdx.y * (MTiles * 8);
    if (rowBase >= rows) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int baseCol = blockIdx.x * 8;
    if (baseCol >= inter) return;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int offset = t * 16;
    const int numKBlocks = width >> 7;
    const int scaleRowG = (baseCol / gateUpBlockK) * numKBlocks;
    const int scaleRowU = ((inter + baseCol) / gateUpBlockK) * numKBlocks;
    const float scaleMult = Fp8HalfScaleMultiplier();

    int tok[MTiles];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        tok[mt] = min(rowBase + mt * 8 + g, rows - 1);
    }

    const uint8_t *w0[1] = {gateUpW + size_t(baseCol + g) * width};
    const uint8_t *w1[1] = {gateUpW + size_t(inter + baseCol + g) * width};
    const bool valid0[1] = {true};
    const bool valid1[1] = {true};

    if (warp < numKBlocks) {
        PrefetchGlobalL1(w0[0] + warp * 128 + offset);
        PrefetchGlobalL1(w0[0] + warp * 128 + 64 + offset);
        PrefetchGlobalL1(w1[0] + warp * 128 + offset);
        PrefetchGlobalL1(w1[0] + warp * 128 + 64 + offset);
    }

    float sum[1][MTiles][4]{};
    for (int kb = warp; kb < numKBlocks; kb += KW) {
        if (kb + KW < numKBlocks) {
            PrefetchGlobalL1(w0[0] + (kb + KW) * 128 + offset);
            PrefetchGlobalL1(w0[0] + (kb + KW) * 128 + 64 + offset);
            PrefetchGlobalL1(w1[0] + (kb + KW) * 128 + offset);
            PrefetchGlobalL1(w1[0] + (kb + KW) * 128 + 64 + offset);
        }
        const float scG = __ldg(gateUpScales + scaleRowG + kb) * scaleMult;
        const float scU = __ldg(gateUpScales + scaleRowU + kb) * scaleMult;
        float acc[1][MTiles][4]{};
        DotRowMajorBlock128Half<half, MTiles, 1>(
            w0, w1, valid0, valid1, x, tok, width, kb * 128, offset, acc);
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            sum[0][mt][0] = fmaf(acc[0][mt][0], scG, sum[0][mt][0]);
            sum[0][mt][1] = fmaf(acc[0][mt][1], scG, sum[0][mt][1]);
            sum[0][mt][2] = fmaf(acc[0][mt][2], scU, sum[0][mt][2]);
            sum[0][mt][3] = fmaf(acc[0][mt][3], scU, sum[0][mt][3]);
        }
    }

    __shared__ float4 scratch[MTiles][KW][32];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        scratch[mt][warp][lane] = {sum[0][mt][0], sum[0][mt][1], sum[0][mt][2], sum[0][mt][3]};
    }
    __syncthreads();

    for (int mt = warp; mt < MTiles; mt += KW) {
        float4 v = scratch[mt][0][lane];
#pragma unroll
        for (int w = 1; w < KW; ++w) {
            const float4 tmp = scratch[mt][w][lane];
            v.x += tmp.x; v.y += tmp.y; v.z += tmp.z; v.w += tmp.w;
        }
        const int feat = baseCol + g;
        const int token0 = rowBase + mt * 8 + t * 2;
        if (token0 < rows) {
            hiddenOut[size_t(token0) * inter + feat] = __float2half_rn((v.x / (1.0f + expf(-v.x))) * v.z);
        }
        if (token0 + 1 < rows) {
            hiddenOut[size_t(token0 + 1) * inter + feat] = __float2half_rn((v.y / (1.0f + expf(-v.y))) * v.w);
        }
    }
#else
    (void)x; (void)gateUpW; (void)gateUpScales; (void)gateUpBlockK;
    (void)hiddenOut;
    (void)rows; (void)width; (void)inter;
#endif
}

// Marlin-packed variant of fused GateUp + SwiGLU (+ optional scalar gate).
// Each CTA computes 16 matching Gate + 16 Up rows sharing the exact same input loads.
template <int KW, int MTiles>
__global__ __launch_bounds__(KW * 32, 2)
void Fp8SharedGateUpSwigluMarlinKernel(
    const half *__restrict__ x,
    const uint32_t *__restrict__ gateUpMarlin, const float *__restrict__ gateUpScales, int gateUpBlockK,
    half *__restrict__ hiddenOut,
    int rows, int width, int inter)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int rowBase = blockIdx.y * (MTiles * 8);
    if (rowBase >= rows) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int baseCol = blockIdx.x * 16;
    if (baseCol >= inter) return;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int numKBlocks = width >> 7;
    const int nTiles = (2 * inter) >> 6;
    const int nTileG = baseCol >> 6;
    const int subG = (baseCol >> 4) & 3;
    const int nTileU = (inter + baseCol) >> 6;
    const int subU = ((inter + baseCol) >> 4) & 3;
    const int scaleRowG = (baseCol / gateUpBlockK) * numKBlocks;
    const int scaleRowU = ((inter + baseCol) / gateUpBlockK) * numKBlocks;
    const float scaleMult = Fp8HalfScaleMultiplier();

    int tok[MTiles];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        tok[mt] = min(rowBase + mt * 8 + g, rows - 1);
    }

    float sumG[1][MTiles][4]{};
    float sumU[1][MTiles][4]{};
    for (int kb = warp; kb < numKBlocks; kb += KW) {
        const float scG = __ldg(gateUpScales + scaleRowG + kb) * scaleMult;
        const float scU = __ldg(gateUpScales + scaleRowU + kb) * scaleMult;
        float accG[1][MTiles][4]{};
        float accU[1][MTiles][4]{};
        DotMarlinBlock128Half<half, MTiles, 1>(
            gateUpMarlin, nTiles, nTileG, subG, x, tok, width, kb, g, t, accG);
        DotMarlinBlock128Half<half, MTiles, 1>(
            gateUpMarlin, nTiles, nTileU, subU, x, tok, width, kb, g, t, accU);
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sumG[0][mt][i] = fmaf(accG[0][mt][i], scG, sumG[0][mt][i]);
                sumU[0][mt][i] = fmaf(accU[0][mt][i], scU, sumU[0][mt][i]);
            }
        }
    }

    __shared__ float4 sG[MTiles][KW][32];
    __shared__ float4 sU[MTiles][KW][32];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        sG[mt][warp][lane] = {sumG[0][mt][0], sumG[0][mt][1], sumG[0][mt][2], sumG[0][mt][3]};
        sU[mt][warp][lane] = {sumU[0][mt][0], sumU[0][mt][1], sumU[0][mt][2], sumU[0][mt][3]};
    }
    __syncthreads();

    for (int mt = warp; mt < MTiles; mt += KW) {
        float4 vg = sG[mt][0][lane];
        float4 vu = sU[mt][0][lane];
#pragma unroll
        for (int w = 1; w < KW; ++w) {
            const float4 tg = sG[mt][w][lane];
            const float4 tu = sU[mt][w][lane];
            vg.x += tg.x; vg.y += tg.y; vg.z += tg.z; vg.w += tg.w;
            vu.x += tu.x; vu.y += tu.y; vu.z += tu.z; vu.w += tu.w;
        }
        const int feat0 = baseCol + g;
        const int feat1 = feat0 + 8;
        const int token0 = rowBase + mt * 8 + t * 2;
        if (token0 < rows) {
            hiddenOut[size_t(token0) * inter + feat0] = __float2half_rn((vg.x / (1.0f + expf(-vg.x))) * vu.x);
            hiddenOut[size_t(token0) * inter + feat1] = __float2half_rn((vg.z / (1.0f + expf(-vg.z))) * vu.z);
        }
        if (token0 + 1 < rows) {
            hiddenOut[size_t(token0 + 1) * inter + feat0] = __float2half_rn((vg.y / (1.0f + expf(-vg.y))) * vu.y);
            hiddenOut[size_t(token0 + 1) * inter + feat1] = __float2half_rn((vg.w / (1.0f + expf(-vg.w))) * vu.w);
        }
    }
#else
    (void)x; (void)gateUpMarlin; (void)gateUpScales; (void)gateUpBlockK;
    (void)hiddenOut;
    (void)rows; (void)width; (void)inter;
#endif
}

// Kernel 2: FP8 Shared Expert Down projection + optional fused * sigmoid(scalarGate) -> OutT (FP32 or FP16).
template <int KW, int MTiles, int SubsW, bool ApplySigmoid, typename GateInT, typename OutT, bool HasMarlin>
__global__ __launch_bounds__(KW * 32, 2)
void Fp8SharedDownKernel(
    const half *__restrict__ hiddenH,
    const void *__restrict__ downW, const float *__restrict__ downScales, int downBlockK, int downMarlin,
    const GateInT *__restrict__ scalarGate,
    OutT *__restrict__ output,
    int rows, int inter, int width)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr bool RowInner = (MTiles <= 2);
    const int rowBase = (RowInner ? blockIdx.x : blockIdx.y) * (MTiles * 8);
    const int baseRow = (RowInner ? blockIdx.y : blockIdx.x) * (SubsW * 16);
    if (baseRow >= width || rowBase >= rows) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int offset = t * 16;

    const int numKBlocks = inter >> 7;
    const int scaleRowOff = (baseRow / downBlockK) * numKBlocks;
    const float scaleMult = Fp8HalfScaleMultiplier();

    int tok[MTiles];
#pragma unroll
    for (int mt = 0; mt < MTiles; ++mt) {
        tok[mt] = min(rowBase + mt * 8 + g, rows - 1);
    }

    float sum[SubsW][MTiles][4]{};
    const int useMarlin = HasMarlin ? downMarlin : 0;
    if (useMarlin) {
        const uint32_t *wMarlin = static_cast<const uint32_t *>(downW);
        const int nTiles = width >> 6;
        const int nTile = baseRow >> 6;
        const int subBase = (baseRow >> 4) & 3;
        for (int kb = warp; kb < numKBlocks; kb += KW) {
            const float sc = __ldg(downScales + scaleRowOff + kb) * scaleMult;
            float acc[SubsW][MTiles][4]{};
            DotMarlinBlock128Half<half, MTiles, SubsW>(
                wMarlin, nTiles, nTile, subBase, hiddenH, tok, inter, kb, g, t, acc);
#pragma unroll
            for (int s = 0; s < SubsW; ++s) {
#pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) sum[s][mt][i] = fmaf(acc[s][mt][i], sc, sum[s][mt][i]);
                }
            }
        }
    } else {
        const uint8_t *weight = static_cast<const uint8_t *>(downW);
        const uint8_t *w0[SubsW], *w1[SubsW];
        bool valid0[SubsW], valid1[SubsW];
#pragma unroll
        for (int s = 0; s < SubsW; ++s) {
            const int r0 = baseRow + s * 16 + g;
            const int r1 = r0 + 8;
            valid0[s] = (r0 < width);
            valid1[s] = (r1 < width);
            w0[s] = weight + size_t(valid0[s] ? r0 : 0) * inter;
            w1[s] = weight + size_t(valid1[s] ? r1 : 0) * inter;
        }
        for (int kb = warp; kb < numKBlocks; kb += KW) {
            const float sc = __ldg(downScales + scaleRowOff + kb) * scaleMult;
            float acc[SubsW][MTiles][4]{};
            DotRowMajorBlock128Half<half, MTiles, SubsW>(
                w0, w1, valid0, valid1, hiddenH, tok, inter, kb * 128, offset, acc);
#pragma unroll
            for (int s = 0; s < SubsW; ++s) {
#pragma unroll
                for (int mt = 0; mt < MTiles; ++mt) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) sum[s][mt][i] = fmaf(acc[s][mt][i], sc, sum[s][mt][i]);
                }
            }
        }
    }

    __shared__ float4 scratch[SubsW][MTiles][KW][32];
#pragma unroll
    for (int s = 0; s < SubsW; ++s) {
#pragma unroll
        for (int mt = 0; mt < MTiles; ++mt) {
            scratch[s][mt][warp][lane] = {sum[s][mt][0], sum[s][mt][1], sum[s][mt][2], sum[s][mt][3]};
        }
    }
    __syncthreads();

    constexpr int totalTasks = SubsW * MTiles;
    for (int task = warp; task < totalTasks; task += KW) {
        const int s = task / MTiles;
        const int mt = task - s * MTiles;
        const int feat0 = baseRow + s * 16 + g;
        const int feat1 = feat0 + 8;
        if (feat0 >= width) continue;
        float4 v = scratch[s][mt][0][lane];
#pragma unroll
        for (int w = 1; w < KW; ++w) {
            const float4 tmp = scratch[s][mt][w][lane];
            v.x += tmp.x; v.y += tmp.y; v.z += tmp.z; v.w += tmp.w;
        }
        const int token0 = rowBase + mt * 8 + t * 2;
        auto writeOut = [&](int tokIdx, float a, float b) {
            if constexpr (ApplySigmoid) {
                float gv;
                if constexpr (std::is_same_v<GateInT, half>) gv = __half2float(__ldg(scalarGate + tokIdx));
                else gv = __ldg(scalarGate + tokIdx);
                const float prob = 1.0f / (1.0f + expf(-gv));
                a *= prob;
                b *= prob;
            }
            if constexpr (std::is_same_v<OutT, half>) {
                output[size_t(tokIdx) * width + feat0] = __float2half_rn(a);
                if (feat1 < width) output[size_t(tokIdx) * width + feat1] = __float2half_rn(b);
            } else {
                output[size_t(tokIdx) * width + feat0] = a;
                if (feat1 < width) output[size_t(tokIdx) * width + feat1] = b;
            }
        };
        if (token0 < rows) writeOut(token0, v.x, v.z);
        if (token0 + 1 < rows) writeOut(token0 + 1, v.y, v.w);
    }
#else
    (void)hiddenH; (void)downW; (void)downScales; (void)downBlockK; (void)downMarlin;
    (void)scalarGate; (void)output; (void)rows; (void)inter; (void)width;
#endif
}

// Fast portable FP8 N=1 GEMV for prefill scalar gate (4 rows/CTA, 128 threads).
__global__ __launch_bounds__(128)
void Fp8ScalarGateN1HalfKernel(
    const half *__restrict__ x, const uint8_t *__restrict__ w,
    const float *__restrict__ scales, half *__restrict__ out, int M, int K)
{
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= M) return;
    const int lane = threadIdx.x & 31;
    const int halfLane = lane & 15;
    const int blkOff = lane >> 4;
    const uint4 *xRow = reinterpret_cast<const uint4 *>(x + size_t(row) * K);
    const uint2 *wVec = reinterpret_cast<const uint2 *>(w);
    const float scaleMult = Fp8HalfScaleMultiplier();
    float acc = 0.0f;
    const int numPairs = K / 256;
    for (int p = 0; p < numPairs; ++p) {
        const int blk = p * 2 + blkOff;
        const int vIdx = blk * 16 + halfLane;
        const uint4 xv = __ldg(xRow + vIdx);
        const uint2 wv = __ldg(wVec + vIdx);
        const half2 *xh = reinterpret_cast<const half2 *>(&xv);
        const uint32_t u0 = DecodeE4m3LowPairU32(wv.x);
        const uint32_t u1 = DecodeE4m3HighPairU32(wv.x);
        const uint32_t u2 = DecodeE4m3LowPairU32(wv.y);
        const uint32_t u3 = DecodeE4m3HighPairU32(wv.y);
        const float2 w0 = __half22float2(*reinterpret_cast<const half2 *>(&u0));
        const float2 w1 = __half22float2(*reinterpret_cast<const half2 *>(&u1));
        const float2 w2 = __half22float2(*reinterpret_cast<const half2 *>(&u2));
        const float2 w3 = __half22float2(*reinterpret_cast<const half2 *>(&u3));
        const float2 x0 = __half22float2(xh[0]);
        const float2 x1 = __half22float2(xh[1]);
        const float2 x2 = __half22float2(xh[2]);
        const float2 x3 = __half22float2(xh[3]);
        float d = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, fmaf(x1.x, w1.x, x1.y * w1.y)));
        d = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, d))));
        acc = fmaf(d, __ldg(scales + blk) * scaleMult, acc);
    }
    if ((K & 255) != 0 && blkOff == 0) {
        const int blk = numPairs * 2;
        const int vIdx = blk * 16 + halfLane;
        const uint4 xv = __ldg(xRow + vIdx);
        const uint2 wv = __ldg(wVec + vIdx);
        const half2 *xh = reinterpret_cast<const half2 *>(&xv);
        const uint32_t u0 = DecodeE4m3LowPairU32(wv.x);
        const uint32_t u1 = DecodeE4m3HighPairU32(wv.x);
        const uint32_t u2 = DecodeE4m3LowPairU32(wv.y);
        const uint32_t u3 = DecodeE4m3HighPairU32(wv.y);
        const float2 w0 = __half22float2(*reinterpret_cast<const half2 *>(&u0));
        const float2 w1 = __half22float2(*reinterpret_cast<const half2 *>(&u1));
        const float2 w2 = __half22float2(*reinterpret_cast<const half2 *>(&u2));
        const float2 w3 = __half22float2(*reinterpret_cast<const half2 *>(&u3));
        const float2 x0 = __half22float2(xh[0]);
        const float2 x1 = __half22float2(xh[1]);
        const float2 x2 = __half22float2(xh[2]);
        const float2 x3 = __half22float2(xh[3]);
        float d = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, fmaf(x1.x, w1.x, x1.y * w1.y)));
        d = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, d))));
        acc = fmaf(d, __ldg(scales + blk) * scaleMult, acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) out[row] = __float2half_rn(acc);
}

template<bool Marlin>
__global__ void FloatTileSharedGateUp(const float *x, const FloatTile *tiles, FloatProjectionWeight w,
        FloatProjectionWeight scalarWeight, const half *halfGate, float *hidden, float *gate, float2 *parts, int inter, int rows) {
    const int cb = blockIdx.x * 16, rb = blockIdx.y * 8;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (cb >= inter) {
        if (blockIdx.z) return;
        const int row = rb + blockIdx.x - inter / 16;
        if (row >= rows) return;
        const float *src = x + size_t(row) * w.inner;
        float value[1]{};
        if (halfGate) {
            for (int i = threadIdx.x; i < w.inner; i += blockDim.x)
                value[0] = fmaf(src[i], __half2float(halfGate[i]), value[0]);
            for (int d = 16; d; d >>= 1) value[0] += __shfl_down_sync(0xffffffffu, value[0], d);
        } else {
            FloatWarpProjection<1, false>(scalarWeight, src, 0, 1, value, warp, 8);
        }
        __shared__ float partial[8];
        if (!lane) partial[warp] = value[0];
        __syncthreads();
        if (!warp) {
            float s = lane < 8 ? partial[lane] : 0.f;
            for (int d = 4; d; d >>= 1) s += __shfl_down_sync(0xffffffffu, s, d);
            if (!lane) gate[row] = s;
        }
        return;
    }
    float sum[4]{};
    const int blocks = w.inner / 128;
    const int col = cb + (warp >= 4 ? inter : 0);
    for (int kb = blockIdx.z * 4 + warp % 4; kb < blocks; kb += 4 * gridDim.z)
        FloatTileDot<Marlin>(w, x, tiles[size_t(blockIdx.y) * blocks + kb], rb, col, kb, rows, sum);
    __shared__ float4 partial[8][32];
    partial[warp][lane] = {sum[0], sum[1], sum[2], sum[3]};
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const int row = rb + lane % 4 * 2 + v % 2;
        if (row >= rows) continue;
        float g = 0.f, u = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            g += reinterpret_cast<const float *>(&partial[i][lane])[v];
            u += reinterpret_cast<const float *>(&partial[i+4][lane])[v];
        }
        const size_t offset = size_t(row) * inter + cb + lane / 4 + v / 2 * 8;
        if (parts) parts[size_t(blockIdx.z) * rows * inter + offset] = {g, u};
        else hidden[offset] = (g / (1.f + expf(-g))) * u;
    }
}

// Each CTA packs eight FP32 hidden rows in shared memory, then projects 128 output columns.
__global__ void Sm75SharedDown256(const float *hidden, FloatProjectionWeight w, float *out,
                                  const float *gate, int rows) {
    constexpr int inner = 256, width = 2048;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int firstRow = blockIdx.y * 8, firstCol = (blockIdx.x * 8 + warp) * 16;
    __shared__ FloatTile tiles[2];
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
        const float *x = hidden + size_t(firstRow + warp) * inner + kb * 128;
        PackFloatFragment<true>(tiles[kb], __ldg(reinterpret_cast<const float4 *>(x) + lane), warp);
    }
    __syncthreads();
    w.inner = inner;
    w.columns = width;
    float sum[4]{};
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
        float partial[4]{};
        FloatTileDotRows<1, true, true, true>(w, hidden, &tiles[kb], firstRow, firstCol, kb, rows, &partial);
#pragma unroll
        for (int v = 0; v < 4; ++v) sum[v] += partial[v];
    }
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        const int row = firstRow + 2 * (lane % 4) + v % 2;
        const int col = firstCol + lane / 4 + 8 * (v / 2);
        out[size_t(row) * width + col] = sum[v] * (1.f / (1.f + expf(-gate[row])));
    }
}

template<bool Marlin>
__global__ void FinishSharedHidden(const float2 *parts, float *hidden, FloatTile *tiles, int rows, int inter) {
    const int kb = blockIdx.x, r = blockIdx.y * 2 + threadIdx.x / 32;
    const size_t offset = size_t(min(r, rows - 1)) * inter + kb * 128 + threadIdx.x % 32 * 4;
    float4 lo{}, hi{};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const auto *p = reinterpret_cast<const float4 *>(parts + size_t(s) * rows * inter + offset);
        const float4 a = __ldg(p), b = __ldg(p + 1);
        lo.x += a.x; lo.y += a.y; lo.z += a.z; lo.w += a.w;
        hi.x += b.x; hi.y += b.y; hi.z += b.z; hi.w += b.w;
    }
    auto swiglu = [](float g, float u) { return (g / (1.f + expf(-g))) * u; };
    const float4 v{swiglu(lo.x, lo.y), swiglu(lo.z, lo.w), swiglu(hi.x, hi.y), swiglu(hi.z, hi.w)};
    if (r < rows) *reinterpret_cast<float4 *>(hidden + offset) = v;
    PackFloatFragment<Marlin>(tiles[size_t(r / 8) * gridDim.x + kb], v, r % 8);
}

template<bool Marlin>
__global__ void Fp8SharedFloatGateUp(const float *x, FloatProjectionWeight w,
        FloatProjectionWeight gateWeight, const half *halfGate, float *hidden, float *gate, int inter) {
    const int col = blockIdx.x * 4 + threadIdx.x / 32;
    const int row = blockIdx.y;
    if (col > inter) return;
    x += size_t(row) * w.inner;
    float g[1]{};
    if (col == inter) {
        if (halfGate) {
            for (int i = threadIdx.x & 31; i < w.inner; i += 32)
                g[0] = fmaf(x[i], __half2float(halfGate[i]), g[0]);
            for (int i = 16; i; i >>= 1) g[0] += __shfl_down_sync(0xffffffffu, g[0], i);
        } else {
            FloatWarpProjection<1, false>(gateWeight, x, 0, 1, g);
        }
        if ((threadIdx.x & 31) == 0) gate[row] = g[0];
    } else {
        float u[1]{};
        FloatWarpProjection<1, Marlin>(w, x, col, 1, g);
        FloatWarpProjection<1, Marlin>(w, x, col + inter, 1, u);
        if ((threadIdx.x & 31) == 0) hidden[size_t(row) * inter + col] = (g[0] / (1.f + expf(-g[0]))) * u[0];
    }
}

template<bool Marlin>
__global__ void Fp8SharedFloatDown(const float *hidden, FloatProjectionWeight w, const float *gate, float *out) {
    const int col = blockIdx.x * 4 + threadIdx.x / 32;
    const int row = blockIdx.y;
    if (col >= w.columns) return;
    float sum[1]{};
    FloatWarpProjection<1, Marlin>(w, hidden + size_t(row) * w.inner, col, 1, sum);
    if ((threadIdx.x & 31) == 0) out[size_t(row) * w.columns + col] = sum[0] * (1.f / (1.f + expf(-gate[row])));
}

} // namespace

bool TryFastllmCudaFp8HyperRead(
    const Data &input, const Data *block, const Data *previousInjection,
    Data &norm, Data &down, Data &up, Data *inject, Data *residual, Data &mixed,
    Data *injection, DataType mixedType, int groups, float eps)
{
    return RunFp8HcPipeline(input, block, previousInjection, &norm, down, up, inject,
                            residual, mixed, injection, mixedType, groups, eps);
}

bool TryFastllmCudaFp8HyperMix(
    const Data &normalized, Data &down, Data &up, Data *inject,
    int groups, DataType mixedType, Data &mixed, Data *injection)
{
    return RunFp8HcPipeline(normalized, nullptr, nullptr, nullptr, down, up, inject,
                            nullptr, mixed, injection, mixedType, groups, 0.0f);
}

bool TryFastllmCudaFp8SharedExpert(
    const Data &input, Data &gateUpWeight, Data &downWeight, Data &gateWeight,
    Data &gateUp, Data &hidden, Data &gate, Data &output)
{
    if (input.dataDevice != DataDevice::CUDA || input.dataType != DataType::FLOAT32 ||
        input.multiDeviceData || input.dims.empty() || input.dims.back() <= 0 ||
        downWeight.dims.size() != 2 || gateUpWeight.dims.size() != 2 || gateWeight.dims.size() != 2) {
        return false;
    }
    const int width = input.dims.back();
    const int inter = downWeight.dims[1];
    if (width < 128 || (width % 128) != 0 || inter < 128 || (inter % 128) != 0 ||
        downWeight.dims[0] != width ||
        gateUpWeight.dims != std::vector<int>({2 * inter, width}) ||
        gateWeight.dims != std::vector<int>({1, width})) {
        return false;
    }
    const uint64_t rows64 = input.Count(0) / width;
    if (rows64 == 0 || rows64 > 64) return false;
    const int rows = static_cast<int>(rows64);

    // Match FastllmCudaQwen4SharedExpert workspace dtype contract.
    for (const Data *ws : std::initializer_list<const Data *>{&gateUp, &hidden, &gate, &output}) {
        if (ws->dataType != DataType::FLOAT32 || ws->isFake || ws->multiDeviceData) return false;
    }

    const int device = input.dataDeviceIds.empty() ? FastllmCudaGetDevice() : input.dataDeviceIds[0];
    CudaDeviceScope guard(input.dataDeviceIds);
    if (!Fp8FusedImageSupports()) return false;
    if (device != FastllmCudaGetDevice() ||
        !cuda::low_latency::DenseData(input, device)) {
        return false;
    }

    bool gateUpMarlin = false;
    if (!ValidBlock128Fp8Weight(gateUpWeight, device, width, 2 * inter, gateUpMarlin) ||
        (inter % gateUpWeight.blockK) != 0) {
        return false;
    }
    bool downMarlin = false;
    if (!ValidBlock128Fp8Weight(downWeight, device, inter, width, downMarlin)) return false;

    const bool gateIsFp8 = (gateWeight.dataType == DataType::FP8_E4M3);
    if (gateIsFp8) {
        if (!ValidBlock128Fp8RowMajor(gateWeight, device, width, 1)) return false;
    } else if (gateWeight.dataType == DataType::FLOAT16) {
        if (!cuda::low_latency::DenseData(gateWeight, device)) {
            return false;
        }
    } else {
        return false;
    }

    const float *gateUpScales = FastllmCudaBlockFp8Scales(gateUpWeight);
    const float *downScales = FastllmCudaBlockFp8Scales(downWeight);
    const float *gateScales = gateIsFp8 ? FastllmCudaBlockFp8Scales(gateWeight) : nullptr;
    if (!gateUpScales || !downScales || (gateIsFp8 && !gateScales)) return false;

    Data *outs[3] = {&hidden, &gate, &output};
    const int widths[3] = {inter, 1, width};
    for (int i = 0; i < 3; ++i) {
        outs[i]->ToDevice(DataDevice::CUDA, input.dataDeviceIds, false);
        auto dims = input.dims;
        dims.back() = widths[i];
        outs[i]->Resize(dims);
        outs[i]->Allocate(false);
        if (!outs[i]->cudaData) return false;
    }

    cudaStream_t stream = cudaStreamPerThread;
    const auto gateUpW = FloatWeight(gateUpWeight, gateUpScales);
    const auto downW = FloatWeight(downWeight, downScales);
    const auto gateW = gateIsFp8 ? FloatWeight(gateWeight, gateScales) : FloatProjectionWeight{};
    void *packed = nullptr;
    const bool splitGate = rows <= 8 && inter <= 512 && width >= 2048;
    const size_t tileBytes = FloatTileCount(rows, std::max(width, inter)) * sizeof(FloatTile);
    const size_t partialBytes = splitGate ? size_t(4) * rows * inter * sizeof(float2) : 0;
    if (rows >= 2 && FastllmCudaTryMalloc(&packed, tileBytes + partialBytes) ==
        FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
        std::unique_ptr<void, decltype(&FastllmCudaFree)> lease(packed, FastllmCudaFree);
        auto *tiles = static_cast<FloatTile *>(packed);
        auto *parts = splitGate ? reinterpret_cast<float2 *>(static_cast<char *>(packed) + tileBytes) : nullptr;
        const float *x = static_cast<const float *>(input.cudaData);
        float *h = static_cast<float *>(hidden.cudaData), *g = static_cast<float *>(gate.cudaData);
        PackFloatInput(x, tiles, rows, width, gateUpMarlin);
        auto launch = [&](auto tag) {
            FloatTileSharedGateUp<decltype(tag)::value><<<dim3(inter / 16 + std::min(rows, 8), (rows + 7) / 8, splitGate ? 4 : 1), 256, 0, stream>>>(
                x, tiles, gateUpW, gateW, gateIsFp8 ? nullptr : static_cast<const half *>(gateWeight.cudaData),
                h, g, parts, inter, rows);
        };
        if (gateUpMarlin) launch(std::true_type{}); else launch(std::false_type{});
        if (rows == 32 && inter == 256 && width == 2048 && downMarlin && FastllmCudaRuntimeArch() == 75) {
            Sm75SharedDown256<<<dim3(width / 128, rows / 8), 256, 0, stream>>>(
                h, downW, static_cast<float *>(output.cudaData), g, rows);
            return cudaGetLastError() == cudaSuccess;
        }
        if (splitGate) {
            auto finish = [&](auto tag) {
                FinishSharedHidden<decltype(tag)::value><<<dim3(inter / 128, 4 * ((rows + 7) / 8)), 64, 0, stream>>>(
                    parts, h, tiles, rows, inter);
            };
            if (downMarlin) finish(std::true_type{}); else finish(std::false_type{});
        } else {
            PackFloatInput(h, tiles, rows, inter, downMarlin);
        }
        LaunchFloatTileLinear<true>(h, tiles, downW, downMarlin, static_cast<float *>(output.cudaData),
                                    rows, nullptr, 1, g);
        return cudaGetLastError() == cudaSuccess;
    }
    auto launchGateUp = [&](auto tag) {
        Fp8SharedFloatGateUp<decltype(tag)::value><<<dim3((inter + 4) / 4, rows), 128, 0, stream>>>(
            static_cast<const float *>(input.cudaData), gateUpW, gateW,
            gateIsFp8 ? nullptr : static_cast<const half *>(gateWeight.cudaData),
            static_cast<float *>(hidden.cudaData), static_cast<float *>(gate.cudaData), inter);
    };
    auto launchDown = [&](auto tag) {
        Fp8SharedFloatDown<decltype(tag)::value><<<dim3((width + 3) / 4, rows), 128, 0, stream>>>(
            static_cast<const float *>(hidden.cudaData), downW, static_cast<const float *>(gate.cudaData),
            static_cast<float *>(output.cudaData));
    };
    if (gateUpMarlin) launchGateUp(std::true_type{});
    else launchGateUp(std::false_type{});
    if (downMarlin) launchDown(std::true_type{});
    else launchDown(std::false_type{});
    return cudaGetLastError() == cudaSuccess;
}

bool TryFastllmCudaFp8SharedExpertPrefill(
    const Data &activation, Data &gateUpWeight, Data &downWeight, Data &gateWeight,
    Data &scalarOut, Data &out, bool fuseGateToF32)
{
    const auto &devices = activation.dataDeviceIds;
    if (devices.size() != 1 || activation.dataType != DataType::FLOAT16 ||
        activation.dims.size() != 2) {
        return false;
    }
    CudaDeviceScope guard(devices);
    if (!Fp8FusedImageSupports()) return false;
    const int device = devices.front();
    if (device != FastllmCudaGetDevice() || !cuda::low_latency::DenseData(activation, device)) {
        return false;
    }
    const int rows = activation.dims[0];
    const int width = activation.dims[1];
    if (rows < 1 || rows > 65535 || width < 128 || (width % 128) != 0) return false;
    if (gateUpWeight.dims.size() != 2 || downWeight.dims.size() != 2 ||
        gateWeight.dims != std::vector<int>({1, width})) {
        return false;
    }
    const int inter = downWeight.dims[1];
    if (inter < 128 || (inter % 128) != 0 || downWeight.dims[0] != width ||
        gateUpWeight.dims != std::vector<int>({2 * inter, width})) {
        return false;
    }
    bool gateUpMarlin = false;
    if (!ValidBlock128Fp8Weight(gateUpWeight, device, width, 2 * inter, gateUpMarlin) ||
        (inter % gateUpWeight.blockK) != 0 ||
        !ValidBlock128Fp8RowMajor(gateWeight, device, width, 1)) {
        return false;
    }
    bool downMarlin = false;
    if (!ValidBlock128Fp8Weight(downWeight, device, inter, width, downMarlin)) return false;

    const DataType expectedOut = fuseGateToF32 ? DataType::FLOAT32 : DataType::FLOAT16;
    if (scalarOut.dataType != DataType::FLOAT16 || !cuda::low_latency::DenseData(scalarOut, device) ||
        scalarOut.dims != std::vector<int>({rows, 1}) ||
        out.dataType != expectedOut || !cuda::low_latency::DenseData(out, device) ||
        out.dims != std::vector<int>({rows, width})) {
        return false;
    }

    const float *gateUpScales = FastllmCudaBlockFp8Scales(gateUpWeight);
    const float *downScales = FastllmCudaBlockFp8Scales(downWeight);
    const float *gateScales = FastllmCudaBlockFp8Scales(gateWeight);
    if (!gateUpScales || !downScales || !gateScales) return false;

    Data hidden;
    if (!qwen4::PrepareOutput(hidden, DataType::FLOAT16, {rows, inter}, device)) return false;

    cudaStream_t stream = cudaStreamPerThread;
    constexpr int MT = 4; // 32 rows/CTA
    const int mBlocks = (rows + MT * 8 - 1) / (MT * 8);

    // 1. Fused FP8 GateUp + SwiGLU -> FP16 hidden (tiles in grid.x to share large activation X in L2!)
    if (gateUpMarlin) {
        Fp8SharedGateUpSwigluMarlinKernel<4, MT>
            <<<dim3(inter >> 4, mBlocks), 128, 0, stream>>>(
                static_cast<const half *>(activation.cudaData),
                static_cast<const uint32_t *>(gateUpWeight.cudaData), gateUpScales, gateUpWeight.blockK,
                static_cast<half *>(hidden.cudaData),
                rows, width, inter);
    } else {
        Fp8SharedGateUpSwigluKernel<4, MT>
            <<<dim3(inter >> 3, mBlocks), 128, 0, stream>>>(
                static_cast<const half *>(activation.cudaData),
                static_cast<const uint8_t *>(gateUpWeight.cudaData), gateUpScales, gateUpWeight.blockK,
                static_cast<half *>(hidden.cudaData),
                rows, width, inter);
    }

    // 2. Fast FP8 N=1 scalar gate GEMV (4 rows/CTA)
    Fp8ScalarGateN1HalfKernel<<<dim3((rows + 3) / 4), 128, 0, stream>>>(
        static_cast<const half *>(activation.cudaData),
        static_cast<const uint8_t *>(gateWeight.cudaData),
        gateScales, static_cast<half *>(scalarOut.cudaData), rows, width);

    // 3. FP8 Down (+ optional fused sigmoid -> FP32, or FP16 for deferred TryMerge)
    const dim3 downGrid((width + 15) / 16, mBlocks);
    auto launchDown = [&](auto kwTag, auto marlinTag) {
        constexpr int KW_DN = decltype(kwTag)::value;
        constexpr bool HM = decltype(marlinTag)::value;
        if (fuseGateToF32) {
            Fp8SharedDownKernel<KW_DN, MT, 1, true, half, float, HM>
                <<<downGrid, KW_DN * 32, 0, stream>>>(
                    static_cast<const half *>(hidden.cudaData),
                    downWeight.cudaData, downScales, downWeight.blockK, downMarlin ? 1 : 0,
                    static_cast<const half *>(scalarOut.cudaData),
                    static_cast<float *>(out.cudaData), rows, inter, width);
        } else {
            Fp8SharedDownKernel<KW_DN, MT, 1, false, half, half, HM>
                <<<downGrid, KW_DN * 32, 0, stream>>>(
                    static_cast<const half *>(hidden.cudaData),
                    downWeight.cudaData, downScales, downWeight.blockK, downMarlin ? 1 : 0,
                    nullptr, static_cast<half *>(out.cudaData), rows, inter, width);
        }
    };
    auto dispatchMarlin = [&](auto kwTag) {
        if (downMarlin) launchDown(kwTag, std::true_type{});
        else launchDown(kwTag, std::false_type{});
    };
    if (inter == 256) dispatchMarlin(std::integral_constant<int, 2>{});
    else dispatchMarlin(std::integral_constant<int, 4>{});

    return cudaGetLastError() == cudaSuccess;
}

} // namespace fastllm
