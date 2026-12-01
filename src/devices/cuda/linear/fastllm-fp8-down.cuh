#pragma once

#include "devices/cuda/fastllm-fp8-small-t.cuh"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <map>

namespace fastllm::fp8add {

// Each warp accumulates four independent 64-column slices. Their final order
// is the same as the 16-warp FP32 reduction used by fp8small::MmaKernel.
struct DownTile {
    static constexpr int channels = 16, rows = 8, columns = 256;
    alignas(16) uint8_t weight[channels][columns];
    alignas(16) half input[rows][columns];
};

__device__ __forceinline__ void StageDownTile(DownTile &tile, const half *x, const uint8_t *w, int k) {
#if __CUDA_ARCH__ >= 1200
    int tid = threadIdx.x;
    // XOR the 16-byte vectors by row to keep adjacent MMA lanes in separate banks.
    auto copy = [](void *dst, const void *src) {
        unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src) : "memory");
    };
#pragma unroll
    for (int i = tid; i < 256; i += 128) {
        int row = i / 16, vec = i % 16;
        copy(&tile.weight[row][(vec ^ (row & 7)) * 16], w + size_t(row) * k + vec * 16);
        int token = i / 32, pair = i % 32;
        copy(&tile.input[token][(pair ^ token) * 8], x + size_t(token) * k + pair * 8);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ void AccumulateDownTile(const DownTile &tile, float (&acc)[4]) {
#if __CUDA_ARCH__ >= 1200
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, group = lane / 4, part = lane % 4;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        int chunk = warp * 4 + step;
        auto weight = [&](int row, int halfTile) {
            __nv_fp8x2_e4m3 pair;
            pair.__x = *reinterpret_cast<const uint16_t *>(
                &tile.weight[row][((chunk ^ (row & 7)) * 16) + part * 2 + halfTile]);
            half2 decoded = static_cast<half2>(pair);
            return *reinterpret_cast<const unsigned *>(&decoded);
        };
        auto input = [&](int halfTile) {
            return *reinterpret_cast<const unsigned *>(
                &tile.input[group][((chunk * 2 + halfTile) ^ group) * 8 + part * 2]);
        };
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                     : "r"(weight(group, 0)), "r"(weight(group + 8, 0)), "r"(weight(group, 8)),
                       "r"(weight(group + 8, 8)), "r"(input(0)), "r"(input(1)));
    }
#endif
}

// Caller supplies eight FP16 rows, N divisible by 16 and K divisible by 1024.
__global__ __launch_bounds__(128) void PipelinedDown(const half *__restrict__ x, const uint8_t *__restrict__ w,
                                                     const float *scales, const float *bias, half *y, int k, int n) {
#if __CUDA_ARCH__ >= 1200
    constexpr int columns = DownTile::columns;
    __shared__ DownTile tiles[3];
    __shared__ float partial[16][128];
    int row = blockIdx.x * DownTile::channels, tid = threadIdx.x;
    int warp = tid / 32, group = tid % 32 / 4, part = tid % 4;
    w += size_t(row) * k;
    StageDownTile(tiles[0], x, w, k);
    StageDownTile(tiles[1], x + columns, w + columns, k);
    float sums[4][4] = {};
    int stage = 0;
    for (int base = 0; base < k; base += 4 * columns) {
#pragma unroll
        for (int slice = 0; slice < 4; ++slice) {
            int ahead = base + (slice + 2) * columns;
            if (ahead < k)
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            else
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            if (ahead < k)
                StageDownTile(tiles[(stage + 2) % 3], x + ahead, w + ahead, k);
            AccumulateDownTile(tiles[stage], sums[slice]);
            stage = (stage + 1) % 3;
        }
    }
#pragma unroll
    for (int slice = 0; slice < 4; ++slice) {
        float *p = partial[slice * 4 + warp] + group * 8 + part * 2;
        p[0] = sums[slice][0];
        p[1] = sums[slice][1];
        p[64] = sums[slice][2];
        p[65] = sums[slice][3];
    }
    __syncthreads();
    float dot = 0;
#pragma unroll
    for (int split = 0; split < 16; ++split)
        dot += partial[split][(tid % 16) * 8 + tid / 16];
    int channel = row + tid % 16;
    half projection = __float2half_rn(dot * scales[channel] + (bias ? bias[channel] : 0.f));
    half &out = y[size_t(tid / 16) * n + channel];
    out = __hadd(out, projection);
#endif
}

inline bool UsePipelinedDown(int device, int blocks) {
    if (!fp8small::IsSm120(device)) return false;
    static thread_local std::map<int, int> smCounts;
    auto it = smCounts.find(device);
    if (it == smCounts.end()) {
        cudaFuncAttributes attr{};
        auto status = cudaFuncGetAttributes(&attr, PipelinedDown);
        // An older forward-compatible PTX image does not contain this implementation.
        int smCount = 0;
        if (status == cudaSuccess && attr.ptxVersion >= 120 && attr.binaryVersion >= 120 &&
            attr.maxThreadsPerBlock >= 128)
            status = cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, device);
        if (status != cudaSuccess) {
            cudaGetLastError();
            smCount = 0;
        }
        it = smCounts.emplace(device, smCount).first;
    }
    // With less than one wave the original 16-warp CTA provides more K parallelism.
    return it->second > 0 && blocks >= it->second;
}

} // namespace fastllm::fp8add
