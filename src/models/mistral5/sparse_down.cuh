#pragma once

#include "experts.cuh"
#include "storage.cuh"
#include <type_traits>

namespace fastllm::mistral5 {

// Reorder two consecutive checkpoint rows in place. Their 4096 bytes
// become [16 column pairs][128 scale groups][2 output rows]. This lets
// the next kernel transpose a complete tile in 33 KiB of shared memory.
__global__ void InterleaveDown(Expert *first, int stride) {
    static_assert(ExpertDim == 4096);
    auto *data = first[blockIdx.y * stride].w2 + blockIdx.x * ExpertDim;
    __shared__ __align__(16) unsigned char tile[2][ExpertDim / 2];
    int t = threadIdx.x;
    reinterpret_cast<uint4 *>(tile)[t] = reinterpret_cast<const uint4 *>(data)[t];
    __syncthreads();
    for (int i = t; i < ExpertDim / 2; i += 256) {
        int k = (i % 128) * 16 + i / 128;
        reinterpret_cast<uchar2 *>(data)[i] = make_uchar2(tile[0][k], tile[1][k]);
    }
}

// A block owns the same bytes before and after conversion. Within a
// 256-output strip, each input column becomes one aligned 128-byte read
// for SparseDown<8>. The eight rows per lane follow the four MMA fragments.
template<bool Scales>
__global__ void PackDown(Expert *first, int stride) {
    static_assert(Latent % 256 == 0 && ExpertDim / 32 == 128);
    constexpr int pitch = Scales ? 256 : ExpertDim;
    auto &rec = first[blockIdx.z * stride];
    auto *data = (Scales ? rec.s2 : rec.w2) + blockIdx.y * 128 * pitch + blockIdx.x * 256;
    __shared__ __align__(4) unsigned char tile[256][132];
    int k = threadIdx.x % 128;
    for (int r = threadIdx.x / 128; r < 128; r += 2) {
        auto *src = data + r * pitch;
        uchar2 v;
        if constexpr (Scales) v = make_uchar2(src[k], src[k + 128]);
        else v = reinterpret_cast<const uchar2 *>(src)[k];
        int row = 2 * r;
        int packed = (row & ~63) + (row % 8) * 8 + (row & 32) / 8 + (row & 8) / 4 + (row & 16) / 16;
        tile[packed][k] = v.x;
        tile[packed + 8][k] = v.y;
    }
    __syncthreads();
    int col = threadIdx.x % 64 * 4;
    for (int r = threadIdx.x / 64; r < 128; r += 4) {
        uchar4 v = make_uchar4(tile[col][r], tile[col + 1][r], tile[col + 2][r], tile[col + 3][r]);
        if constexpr (Scales) *reinterpret_cast<uchar4 *>(data + r * pitch + col) = v;
        else {
            auto *pair = reinterpret_cast<unsigned short *>(data + r * pitch + col / 2);
            pair[0] = (v.x & 15) | ((v.y & 15) << 4) | ((v.z & 15) << 8) | ((v.w & 15) << 12);
            pair[64] = (v.x >> 4) | (v.y & 240) | ((v.z & 240) << 4) | ((v.w & 240) << 8);
        }
    }
}

inline void prepareDownWeights(Layer &l, int count = Experts) {
    require(!l.pairDown, "W2 already packed");
    InterleaveDown<<<dim3(Latent / 2, count), 256>>>(l.records, l.expertStride);
    PackDown<false><<<dim3(16, Latent / 256, count), 256>>>(l.records, l.expertStride);
    PackDown<true><<<dim3(1, Latent / 256, count), 256>>>(l.records, l.expertStride);
    check(cudaGetLastError());
    l.pairDown = true;
}

// A warp handles a single route. Only read weights for nonzero W1
// activations. Two adjacent output rows share one FP4 byte. The per-lane
// FMA order, E8M0 scaling and reduction tree match expertRows.
template<int Outputs>
__global__
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__launch_bounds__(512, Outputs == 8 ? 2 : 3)
#endif
void SparseDown(Work w, const Expert *records, int stride) {
    static_assert(Outputs == 4 || Outputs == 8);
    static_assert(Latent % (32 * Outputs) == 0 && ExpertDim % 256 == 0);
    using Packed = std::conditional_t<Outputs == 8, unsigned, unsigned short>;
    using Scale = std::conditional_t<Outputs == 8, uint2, unsigned>;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    // Wide batches reuse cached weight columns across adjacent routes.
    // Short verification batches favor direct indexing and late scale loads.
    int id = Outputs == 8 ? w.order[blockIdx.y] : blockIdx.y;
    int row = (blockIdx.x * 32 + lane) * Outputs;
    const auto &rec = records[w.routes[id] * stride];
    const BF *input = w.expertUp + id * ExpertDim;
    // Pair adjacent eight-value slices to load their scale vector once.
    // Preserve both accumulators until the original 128-column pairs
    // can be added in the shared-memory reduction.
    constexpr bool paired = Outputs == 8;
    const int first = paired ? 2 * warp : warp;
    float sum[2][Outputs] = {};
    #pragma unroll (Outputs == 8 ? 1 : 4)
    for (int i = 0; i < ExpertDim / 256; ++i) {
        const int start = i * 256 + first * 8;
        Scale scales;
        if constexpr (paired)
            scales = __ldcs(reinterpret_cast<const Scale *>(rec.s2 + downScaleOffset(start, row)));
        #pragma unroll
        for (int z = 0; z < 2; ++z) {
            const int k = start + (paired ? 8 : 128) * z;
            Vec8 x = *reinterpret_cast<const Vec8 *>(input + k);
            uint4 bits = *reinterpret_cast<const uint4 *>(&x);
            if (!(bits.x | bits.y | bits.z | bits.w)) continue;
            Packed words[8] = {};
            if constexpr (Outputs == 8) {
                // Issue independent reads before consuming the first column.
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (__bfloat16_as_ushort(x.a[j]))
                        words[j] = __ldcs(reinterpret_cast<const Packed *>(rec.w2 + downOffset(k + j, row)));
                }
            }
            float part[Outputs] = {};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (!__bfloat16_as_ushort(x.a[j])) continue;
                uint4 values;
                unsigned word;
                if constexpr (Outputs == 8) values = unpack8(words[j], 127);
                else word = *reinterpret_cast<const Packed *>(rec.w2 + downOffset(k + j, row));
                #pragma unroll
                for (int r = 0; r < Outputs / 2; ++r) {
                    float2 v;
                    if constexpr (Outputs == 8) v = bfPair(reinterpret_cast<const unsigned *>(&values)[r]);
                    else v = expertPair(word >> (8 * r));
                    part[2 * r] = fmaf(float(x.a[j]), v.x, part[2 * r]);
                    part[2 * r + 1] = fmaf(float(x.a[j]), v.y, part[2 * r + 1]);
                }
            }
            if constexpr (!paired)
                scales = *reinterpret_cast<const Scale *>(rec.s2 + downScaleOffset(k, row));
            #pragma unroll
            for (int r = 0; r < Outputs; ++r) {
                unsigned e = reinterpret_cast<const unsigned char *>(&scales)[r];
                sum[z][r] = fmaf(part[r], __uint_as_float(e << 23), sum[z][r]);
            }
        }
    }
    __shared__ float partial[Outputs][paired ? 32 : 16][32];
    #pragma unroll
    for (int r = 0; r < Outputs; ++r) {
        if constexpr (paired) {
            partial[r][first][lane] = sum[0][r];
            partial[r][first + 1][lane] = sum[1][r];
        } else partial[r][warp][lane] = sum[0][r] + sum[1][r];
    }
    __syncthreads();
    if (warp < Outputs) {
        float a[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            a[j] = partial[warp][j][lane];
            if constexpr (paired) a[j] += partial[warp][j + 16][lane];
        }
        #pragma unroll
        for (int d = 8; d; d >>= 1) {
            #pragma unroll
            for (int j = 0; j < d; ++j) a[j] += a[j + d];
        }
        int r = row + warp;
        int col = (r & ~63) + (r % 64) / 8 + (r & 4) * 8 + (r & 2) * 4 + (r & 1) * 16;
        w.expertDown[id * Latent + col] = BF(a[0]);
    }
}

} // namespace fastllm::mistral5
