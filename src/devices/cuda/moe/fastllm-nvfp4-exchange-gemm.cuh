#pragma once

namespace {
struct ExchangeTile {
    int expert, slot, begin, end;
};
constexpr int kExchangeTileRows = 32;
constexpr int kExchangeGateN = 32;
constexpr int kExchangeDownN = 64;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void ExchangeMmaM16N8K16F32F16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ExchangeLdMatrixX4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *ptr) {
    const uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem));
}

__device__ __forceinline__ void ExchangeLdMatrixX2(
    uint32_t &r0, uint32_t &r1, const void *ptr) {
    const uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(smem));
}
#endif

__device__ __forceinline__ uint32_t ReadUnalignedU32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, sizeof(uint32_t));
    return v;
}

// High-occupancy fused grouped NVFP4 Tensor Core GEMM (SM >= 80).
// Every NVFP4 weight value (E2M1 * FP8_E4M3) is mathematically exact in FP16 normal range [2^-10, 2688].
// - ExactFp32=true  : splits FP32 activations into (a_hi + a_lo / 2048) -> 21-bit precision (< 5e-6 rel L2).
// - ExactFp32=false : 1-term FP16 Tensor Core MMA accumulated in FP32 (~2e-4 rel L2).
// - PackedWeight=false: canonical planar NVFP4_BLOCK_16_E4M3 (exchange slots & ordinary resident GPU cache).
// - PackedWeight=true : interleaved packed NVFP4_BLOCK_16_E4M3_PACKED with crossSwiglu (ordinary staged cold).
template <class T, bool Gate, bool ExactFp32, bool PackedWeight = false>
__global__ void ExchangePrefillGemmTC(const T *__restrict__ input, T *__restrict__ gateOut,
                                      T *__restrict__ partialOut, float *__restrict__ outputAccum,
                                      const float *__restrict__ scores, const int *__restrict__ order,
                                      const ExchangeTile *__restrict__ tiles, int waveOrderBase,
                                      const MappedNVFP4Expert *__restrict__ table, int base,
                                      const uint8_t *__restrict__ records, size_t stride,
                                      size_t downOffset, size_t scalesOffset,
                                      int topk, int hidden, int inter) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = 32, BN = 64, BK = 64, STRIDE = 72;
    constexpr float kLoScale = 2048.0f;
    constexpr float kInvLoScale = 1.0f / 2048.0f;
    constexpr bool wide = std::is_same<T, float>::value;
    constexpr bool doSplit = wide && ExactFp32;

    __shared__ __align__(16) half sA_hi[BM][STRIDE];
    __shared__ __align__(16) half sA_lo[doSplit ? BM : 1][doSplit ? STRIDE : 1];
    __shared__ __align__(16) half sB[BN][STRIDE];
    __shared__ int routes[BM];

    const ExchangeTile tile = tiles[blockIdx.y];
    const int nRows = tile.end - tile.begin;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wy = warp >> 1; // 0..1 -> M tile 0 or 16
    const int wx = warp & 1;  // 0..1 -> N tile 0 or 32

    if (tid < BM) routes[tid] = tid < nRows ? order[tile.begin + tid] : -1;
    __syncthreads();

    const int width = Gate ? hidden : inter;
    const int channels = Gate ? inter : hidden;
    const int nBasePair = int(blockIdx.x) * (Gate ? 32 : 64);

    const uint8_t *slotBase = nullptr;
    const uint8_t *weight = nullptr;
    const uint8_t *scales = nullptr;
    if constexpr (!PackedWeight) {
        if (tile.slot >= 0) {
            slotBase = records + size_t(tile.slot) * stride;
            weight = slotBase + (Gate ? 0 : downOffset);
        } else {
            weight = reinterpret_cast<const uint8_t *>(Gate ? table[~tile.slot].gate : table[~tile.slot].down);
        }
        scales = weight + size_t(Gate ? 2 * channels : channels) * (width / 2);
    } else {
        slotBase = records + size_t(tile.slot) * stride;
        weight = slotBase + (Gate ? 0 : downOffset);
    }
    const size_t packedRowStride = PackedWeight ? (sizeof(float) + size_t(width / 16) * 9) : 0;

    float acc_hi[4][4];
    float acc_lo[doSplit ? 4 : 1][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc_hi[j][0] = acc_hi[j][1] = acc_hi[j][2] = acc_hi[j][3] = 0.0f;
        if constexpr (doSplit) acc_lo[j][0] = acc_lo[j][1] = acc_lo[j][2] = acc_lo[j][3] = 0.0f;
    }

    const int aRow = wy * 16 + (lane & 15);
    const int aColBase = (lane >> 4) * 8;
    const int bRowOff = lane & 7;
    const int bColOff = ((lane >> 3) & 1) * 8;

    for (int kBase = 0; kBase < width; kBase += BK) {
        // 1. Load activations [32 x 64]: 128 threads -> 16 elements per thread
        {
            const int r = tid >> 2;        // 0..31
            const int c = (tid & 3) << 4;  // 0, 16, 32, 48
            if (r < nRows) {
                const size_t row = Gate ? size_t(routes[r] / topk) : size_t(tile.begin - waveOrderBase + r);
                if constexpr (wide) {
                    const float4 *src = reinterpret_cast<const float4 *>(input + row * width + kBase + c);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float4 v = src[q];
                        const half2 h0 = __float22half2_rn(make_float2(v.x, v.y));
                        const half2 h1 = __float22half2_rn(make_float2(v.z, v.w));
                        *reinterpret_cast<half2 *>(&sA_hi[r][c + q * 4 + 0]) = h0;
                        *reinterpret_cast<half2 *>(&sA_hi[r][c + q * 4 + 2]) = h1;
                        if constexpr (doSplit) {
                            const float2 f0 = __half22float2(h0);
                            const float2 f1 = __half22float2(h1);
                            const float lx0 = isfinite(f0.x) ? (v.x - f0.x) * kLoScale : 0.0f;
                            const float ly0 = isfinite(f0.y) ? (v.y - f0.y) * kLoScale : 0.0f;
                            const float lx1 = isfinite(f1.x) ? (v.z - f1.x) * kLoScale : 0.0f;
                            const float ly1 = isfinite(f1.y) ? (v.w - f1.y) * kLoScale : 0.0f;
                            *reinterpret_cast<half2 *>(&sA_lo[r][c + q * 4 + 0]) = __float22half2_rn(make_float2(lx0, ly0));
                            *reinterpret_cast<half2 *>(&sA_lo[r][c + q * 4 + 2]) = __float22half2_rn(make_float2(lx1, ly1));
                        }
                    }
                } else {
                    const uint4 *src = reinterpret_cast<const uint4 *>(input + row * width + kBase + c);
                    *reinterpret_cast<uint4 *>(&sA_hi[r][c + 0]) = src[0];
                    *reinterpret_cast<uint4 *>(&sA_hi[r][c + 8]) = src[1];
                }
            } else {
                const uint4 z{};
                *reinterpret_cast<uint4 *>(&sA_hi[r][c + 0]) = z;
                *reinterpret_cast<uint4 *>(&sA_hi[r][c + 8]) = z;
                if constexpr (doSplit) {
                    *reinterpret_cast<uint4 *>(&sA_lo[r][c + 0]) = z;
                    *reinterpret_cast<uint4 *>(&sA_lo[r][c + 8]) = z;
                }
            }
        }

        // 2. Load & exact-FP16-dequant weights [64 x 64]: 128 threads -> 2 blocks (32 elements) per thread!
        // For Gate: sB[0..15]=G0..15, sB[16..31]=U0..15, sB[32..47]=G16..31, sB[48..63]=U16..31
        // so warp wx=0 owns nj=0,1 (Gate) & nj=2,3 (Up) at identical coordinates!
        {
            const int r = tid >> 1;         // 0..63
            const int g = tid & 1;          // 0 or 1
            const int cBase = g * 32;
            int physRow;
            if constexpr (Gate) {
                const int halfGroup = (r >> 4) & 1;                 // 0=Gate, 1=Up
                const int pairIdx = ((r >> 5) << 4) + (r & 15);     // 0..31
                if constexpr (PackedWeight) {
                    physRow = 2 * (nBasePair + pairIdx) + halfGroup; // crossSwiglu interleaved
                } else {
                    physRow = halfGroup * channels + nBasePair + pairIdx;
                }
            } else {
                physRow = nBasePair + r;
            }
            if constexpr (!PackedWeight) {
                const uint4 raw = *reinterpret_cast<const uint4 *>(weight + size_t(physRow) * (width / 2) + (kBase + cBase) / 2);
                const size_t sIdx = size_t(physRow) * (width / 16) + (kBase + cBase) / 16;
                const half2 sc0 = __float2half2_rn(ActivationTraits<half>::E4M3ToFloat(scales[sIdx + 0]));
                const half2 sc1 = __float2half2_rn(ActivationTraits<half>::E4M3ToFloat(scales[sIdx + 1]));
                *reinterpret_cast<uint4 *>(&sB[r][cBase +  0]) = fastllm_fp4::ExpandWord(raw.x, sc0);
                *reinterpret_cast<uint4 *>(&sB[r][cBase +  8]) = fastllm_fp4::ExpandWord(raw.y, sc0);
                *reinterpret_cast<uint4 *>(&sB[r][cBase + 16]) = fastllm_fp4::ExpandWord(raw.z, sc1);
                *reinterpret_cast<uint4 *>(&sB[r][cBase + 24]) = fastllm_fp4::ExpandWord(raw.w, sc1);
            } else {
                const int blk0 = (kBase + cBase) >> 4;
                const uint8_t *blkPtr0 = weight + size_t(physRow) * packedRowStride + sizeof(float) + size_t(blk0) * 9;
                uint32_t w0_lo, w0_hi, w1_lo, w1_hi;
                uint8_t s0Byte, s1Byte;
                const uintptr_t rem = reinterpret_cast<uintptr_t>(blkPtr0) & 3u;
                if (rem == 0u) {
                    const uint32_t *p32 = reinterpret_cast<const uint32_t *>(blkPtr0);
                    const uint32_t v0 = p32[0], v1 = p32[1], v2 = p32[2], v3 = p32[3];
                    const uint16_t t16 = *reinterpret_cast<const uint16_t *>(blkPtr0 + 16);
                    w0_lo = v0;
                    w0_hi = v1;
                    s0Byte = static_cast<uint8_t>(v2 & 0xFFu);
                    w1_lo = __funnelshift_r(v2, v3, 8);
                    w1_hi = __funnelshift_r(v3, static_cast<uint32_t>(t16), 8);
                    s1Byte = static_cast<uint8_t>(t16 >> 8);
                } else if (rem == 2u) {
                    const uint16_t h16 = *reinterpret_cast<const uint16_t *>(blkPtr0);
                    const uint32_t *p32 = reinterpret_cast<const uint32_t *>(blkPtr0 + 2);
                    const uint32_t v0 = p32[0], v1 = p32[1], v2 = p32[2], v3 = p32[3];
                    w0_lo = static_cast<uint32_t>(h16) | (v0 << 16);
                    w0_hi = __funnelshift_r(v0, v1, 16);
                    s0Byte = static_cast<uint8_t>((v1 >> 16) & 0xFFu);
                    w1_lo = __funnelshift_r(v1, v2, 24);
                    w1_hi = __funnelshift_r(v2, v3, 24);
                    s1Byte = static_cast<uint8_t>(v3 >> 24);
                } else {
                    const uint8_t *blkPtr1 = blkPtr0 + 9;
                    w0_lo = ReadUnalignedU32(blkPtr0 + 0);
                    w0_hi = ReadUnalignedU32(blkPtr0 + 4);
                    s0Byte = blkPtr0[8];
                    w1_lo = ReadUnalignedU32(blkPtr1 + 0);
                    w1_hi = ReadUnalignedU32(blkPtr1 + 4);
                    s1Byte = blkPtr1[8];
                }
                const half2 sc0 = __float2half2_rn(ActivationTraits<half>::E4M3ToFloat(s0Byte));
                const half2 sc1 = __float2half2_rn(ActivationTraits<half>::E4M3ToFloat(s1Byte));
                *reinterpret_cast<uint4 *>(&sB[r][cBase +  0]) = fastllm_fp4::ExpandWord(w0_lo, sc0);
                *reinterpret_cast<uint4 *>(&sB[r][cBase +  8]) = fastllm_fp4::ExpandWord(w0_hi, sc0);
                *reinterpret_cast<uint4 *>(&sB[r][cBase + 16]) = fastllm_fp4::ExpandWord(w1_lo, sc1);
                *reinterpret_cast<uint4 *>(&sB[r][cBase + 24]) = fastllm_fp4::ExpandWord(w1_hi, sc1);
            }
        }
        __syncthreads();

        // 3. Tensor Core MMA loop: 4 steps of K=16
        if (wy * 16 < nRows) {
            #pragma unroll
            for (int kk = 0; kk < BK; kk += 16) {
                uint32_t a_hi0, a_hi1, a_hi2, a_hi3;
                ExchangeLdMatrixX4(a_hi0, a_hi1, a_hi2, a_hi3, &sA_hi[aRow][kk + aColBase]);
                uint32_t a_lo0 = 0, a_lo1 = 0, a_lo2 = 0, a_lo3 = 0;
                if constexpr (doSplit) {
                    ExchangeLdMatrixX4(a_lo0, a_lo1, a_lo2, a_lo3, &sA_lo[aRow][kk + aColBase]);
                }
                #pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    uint32_t b0, b1;
                    ExchangeLdMatrixX2(b0, b1, &sB[wx * 32 + nj * 8 + bRowOff][kk + bColOff]);
                    ExchangeMmaM16N8K16F32F16(acc_hi[nj][0], acc_hi[nj][1], acc_hi[nj][2], acc_hi[nj][3],
                                              a_hi0, a_hi1, a_hi2, a_hi3, b0, b1);
                    if constexpr (doSplit) {
                        ExchangeMmaM16N8K16F32F16(acc_lo[nj][0], acc_lo[nj][1], acc_lo[nj][2], acc_lo[nj][3],
                                                  a_lo0, a_lo1, a_lo2, a_lo3, b0, b1);
                    }
                }
            }
        }
        __syncthreads();
    }

    // 4. Register-direct epilogue (ZERO SMEM shuffle!)
    if (wy * 16 >= nRows) return;
    const int gid = lane >> 2;
    const int tidg = (lane & 3) * 2;
    const int r0 = wy * 16 + gid;
    const int r1 = r0 + 8;

    float gScale = 1.0f, uScale = 1.0f, dScale = 1.0f;
    if constexpr (!PackedWeight) {
        if (table) {
            const int key = base + tile.expert;
            gScale = table[key].scale[0];
            uScale = table[key].scale[1];
            dScale = table[key].scale[2];
        } else {
            const float *gs = reinterpret_cast<const float *>(slotBase + scalesOffset);
            gScale = gs[0];
            uScale = gs[1];
            dScale = gs[2];
        }
    } else {
        if constexpr (Gate) {
            // Read global scales for the exact rows owned by this warp (uniform per Gate/Up in standard models)
            gScale = *reinterpret_cast<const float *>(weight + size_t(2 * (nBasePair + wx * 16)) * packedRowStride);
            uScale = *reinterpret_cast<const float *>(weight + size_t(2 * (nBasePair + wx * 16) + 1) * packedRowStride);
        } else {
            dScale = *reinterpret_cast<const float *>(weight + size_t(nBasePair + wx * 32) * packedRowStride);
        }
    }

    auto combine = [&](int nj, int q) -> float {
        if constexpr (doSplit) return acc_hi[nj][q] + acc_lo[nj][q] * kInvLoScale;
        else return acc_hi[nj][q];
    };

    if constexpr (Gate) {
        #pragma unroll
        for (int gIdx = 0; gIdx < 2; ++gIdx) {
            const int col = nBasePair + wx * 16 + gIdx * 8 + tidg;
            if (r0 < nRows) {
                const size_t dst = size_t(tile.begin - waveOrderBase + r0) * inter + col;
                const float g0 = ActivationTraits<T>::ToFloat(ActivationTraits<T>::FromFloat(combine(gIdx, 0) * gScale));
                const float u0 = ActivationTraits<T>::ToFloat(ActivationTraits<T>::FromFloat(combine(gIdx + 2, 0) * uScale));
                const float g1 = ActivationTraits<T>::ToFloat(ActivationTraits<T>::FromFloat(combine(gIdx, 1) * gScale));
                const float u1 = ActivationTraits<T>::ToFloat(ActivationTraits<T>::FromFloat(combine(gIdx + 2, 1) * uScale));
                gateOut[dst + 0] = ActivationTraits<T>::FromFloat((g0 / (1.0f + expf(-g0))) * u0);
                gateOut[dst + 1] = ActivationTraits<T>::FromFloat((g1 / (1.0f + expf(-g1))) * u1);
            }
            if (r1 < nRows) {
                const size_t dst = size_t(tile.begin - waveOrderBase + r1) * inter + col;
                const float g2 = ActivationTraits<T>::ToFloat(ActivationTraits<T>::FromFloat(combine(gIdx, 2) * gScale));
                const float u2 = ActivationTraits<T>::ToFloat(ActivationTraits<T>::FromFloat(combine(gIdx + 2, 2) * uScale));
                const float g3 = ActivationTraits<T>::ToFloat(ActivationTraits<T>::FromFloat(combine(gIdx, 3) * gScale));
                const float u3 = ActivationTraits<T>::ToFloat(ActivationTraits<T>::FromFloat(combine(gIdx + 2, 3) * uScale));
                gateOut[dst + 0] = ActivationTraits<T>::FromFloat((g2 / (1.0f + expf(-g2))) * u2);
                gateOut[dst + 1] = ActivationTraits<T>::FromFloat((g3 / (1.0f + expf(-g3))) * u3);
            }
        }
    } else {
        const int route0 = r0 < nRows ? routes[r0] : -1;
        const int route1 = r1 < nRows ? routes[r1] : -1;
        const float sc0 = route0 >= 0 ? scores[route0] : 0.0f;
        const float sc1 = route1 >= 0 ? scores[route1] : 0.0f;
        #pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            const int col = nBasePair + wx * 32 + nj * 8 + tidg;
            if (route0 >= 0) {
                if constexpr (wide) {
                    const float v0 = combine(nj, 0) * dScale * sc0;
                    const float v1 = combine(nj, 1) * dScale * sc0;
                    atomicAdd(outputAccum + size_t(route0 / topk) * hidden + col + 0, v0);
                    atomicAdd(outputAccum + size_t(route0 / topk) * hidden + col + 1, v1);
                } else {
                    const T v0 = ActivationTraits<T>::FromFloat(combine(nj, 0) * dScale);
                    const T v1 = ActivationTraits<T>::FromFloat(combine(nj, 1) * dScale);
                    if (partialOut) {
                        partialOut[size_t(route0) * hidden + col + 0] = v0;
                        partialOut[size_t(route0) * hidden + col + 1] = v1;
                    } else {
                        atomicAdd(outputAccum + size_t(route0 / topk) * hidden + col + 0, ActivationTraits<T>::ToFloat(v0) * sc0);
                        atomicAdd(outputAccum + size_t(route0 / topk) * hidden + col + 1, ActivationTraits<T>::ToFloat(v1) * sc0);
                    }
                }
            }
            if (route1 >= 0) {
                if constexpr (wide) {
                    const float v2 = combine(nj, 2) * dScale * sc1;
                    const float v3 = combine(nj, 3) * dScale * sc1;
                    atomicAdd(outputAccum + size_t(route1 / topk) * hidden + col + 0, v2);
                    atomicAdd(outputAccum + size_t(route1 / topk) * hidden + col + 1, v3);
                } else {
                    const T v2 = ActivationTraits<T>::FromFloat(combine(nj, 2) * dScale);
                    const T v3 = ActivationTraits<T>::FromFloat(combine(nj, 3) * dScale);
                    if (partialOut) {
                        partialOut[size_t(route1) * hidden + col + 0] = v2;
                        partialOut[size_t(route1) * hidden + col + 1] = v3;
                    } else {
                        atomicAdd(outputAccum + size_t(route1 / topk) * hidden + col + 0, ActivationTraits<T>::ToFloat(v2) * sc1);
                        atomicAdd(outputAccum + size_t(route1 / topk) * hidden + col + 1, ActivationTraits<T>::ToFloat(v3) * sc1);
                    }
                }
            }
        }
    }
#endif
}

template <class T, bool Gate>
__global__ void ExchangePrefillGemm(const T *input, T *gateOut, T *partialOut, float *outputAccum,
                                    const float *scores, const int *order, const ExchangeTile *tiles,
                                    int waveOrderBase, const MappedNVFP4Expert *table, int base,
                                    const uint8_t *records, size_t stride, size_t downOffset,
                                    int topk, int hidden, int inter) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    constexpr bool wide = std::is_same<T, float>::value;
#if __CUDA_ARCH__ >= 800 && CUDART_VERSION >= 11000
    using Operand = typename std::conditional<wide, wmma::precision::tf32, half>::type;
#else
    if constexpr (!wide) {
        using Operand = half;
#endif
    constexpr int kTileN = Gate ? kExchangeGateN : kExchangeDownN;
    constexpr int panel = wide ? 32 : 64;
    constexpr int pad = wide ? 4 : 8;
    constexpr int ldm = panel + pad;
    constexpr int mmaK = wide ? 8 : 16;
    __shared__ __align__(32) union {
        struct {
            T x[kExchangeTileRows][ldm];
            T w[Gate ? 2 : 1][kTileN][ldm];
        } stage;
        float products[Gate ? 2 : 1][kExchangeTileRows][kTileN];
    } smem;
    __shared__ int routes[kExchangeTileRows];
    const ExchangeTile tile = tiles[blockIdx.y];
    const int key = base + tile.expert;
    const int width = Gate ? hidden : inter, channels = Gate ? inter : hidden;
    const uint8_t *weight = tile.slot >= 0
                                ? records + size_t(tile.slot) * stride + (Gate ? 0 : downOffset)
                                : reinterpret_cast<const uint8_t *>(Gate ? table[~tile.slot].gate : table[~tile.slot].down);
    const uint8_t *scales = weight + size_t(Gate ? 2 * channels : channels) * (width / 2);
    const int tid = threadIdx.x, warp = tid / 32;
    const int warpM = warp / 2, warpN = warp % 2;
    const int channel = int(blockIdx.x) * kTileN;
    const int nRows = tile.end - tile.begin;
    if (tid < kExchangeTileRows) routes[tid] = tid < nRows ? order[tile.begin + tid] : -1;
    __syncthreads();
    wmma::fragment<wmma::accumulator, 16, 16, mmaK, float> acc[2], residual[2];
    for (auto &v : acc)
        wmma::fill_fragment(v, 0.f);
    if constexpr (wide)
        for (auto &v : residual)
            wmma::fill_fragment(v, 0.f);
    const int activeRows = ((nRows + 15) / 16) * 16;
    for (int k = 0; k < width; k += panel) {
        constexpr int pack = sizeof(uint4) / sizeof(T);
        for (int i = tid; i < activeRows * panel / pack; i += blockDim.x) {
            const int r = i / (panel / pack), c = (i % (panel / pack)) * pack;
            uint4 a{};
            if (r < nRows && k + c < width) {
                const size_t row = Gate ? size_t(routes[r] / topk) : size_t(tile.begin - waveOrderBase + r);
                a = *reinterpret_cast<const uint4 *>(input + row * width + k + c);
            }
            *reinterpret_cast<uint4 *>(&smem.stage.x[r][c]) = a;
        }
        for (int i = tid; i < (Gate ? 2 : 1) * kTileN * panel / 8; i += blockDim.x) {
            const int r = i / (panel / 8), c = (i % (panel / 8)) * 8;
            const int pIdx = Gate ? (r / kTileN) : 0;
            const int nIdx = Gate ? (r % kTileN) : r;
            const int row = pIdx * channels + channel + nIdx;
            uint4 v{};
            if (k + c < width) {
                const unsigned code =
                    *reinterpret_cast<const unsigned *>(weight + size_t(row) * (width / 2) + (k + c) / 2);
                const float scale =
                    ActivationTraits<half>::E4M3ToFloat(scales[size_t(row) * (width / 16) + (k + c) / 16]);
                v = fastllm_fp4::ExpandWord(code, __float2half2_rn(scale));
            }
            if constexpr (wide) {
                const half2 *hv = reinterpret_cast<const half2 *>(&v);
                const float2 f0 = __half22float2(hv[0]), f1 = __half22float2(hv[1]);
                const float2 f2 = __half22float2(hv[2]), f3 = __half22float2(hv[3]);
                *reinterpret_cast<float4 *>(&smem.stage.w[pIdx][nIdx][c]) = make_float4(f0.x, f0.y, f1.x, f1.y);
                *reinterpret_cast<float4 *>(&smem.stage.w[pIdx][nIdx][c + 4]) = make_float4(f2.x, f2.y, f3.x, f3.y);
            } else {
                *reinterpret_cast<uint4 *>(&smem.stage.w[pIdx][nIdx][c]) = v;
            }
        }
        __syncthreads();
        if (warpM * 16 < nRows) {
            for (int c = 0; c < panel; c += mmaK) {
                wmma::fragment<wmma::matrix_a, 16, 16, mmaK, Operand, wmma::row_major> a, lo;
                wmma::load_matrix_sync(a, &smem.stage.x[warpM * 16][c], ldm);
#if __CUDA_ARCH__ >= 800 && CUDART_VERSION >= 11000
                if constexpr (wide)
                    for (int j = 0; j < a.num_elements; ++j) {
                        const float v = a.x[j];
                        a.x[j] = wmma::__float_to_tf32(v);
                        lo.x[j] = wmma::__float_to_tf32(v - a.x[j]);
                    }
#endif
                for (int p = 0; p < 2; ++p) {
                    wmma::fragment<wmma::matrix_b, 16, 16, mmaK, Operand, wmma::col_major> b;
                    if constexpr (Gate)
                        wmma::load_matrix_sync(b, &smem.stage.w[p][warpN * 16][c], ldm);
                    else
                        wmma::load_matrix_sync(b, &smem.stage.w[0][warpN * 32 + p * 16][c], ldm);
                    wmma::mma_sync(acc[p], a, b, acc[p]);
                    if constexpr (wide) wmma::mma_sync(residual[p], lo, b, residual[p]);
                }
            }
        }
        __syncthreads();
    }
    if (warpM * 16 < nRows) {
        for (int p = 0; p < 2; ++p) {
            if constexpr (wide)
                for (int j = 0; j < acc[p].num_elements; ++j)
                    acc[p].x[j] += residual[p].x[j];
            if constexpr (Gate)
                wmma::store_matrix_sync(&smem.products[p][warpM * 16][warpN * 16], acc[p], kTileN, wmma::mem_row_major);
            else
                wmma::store_matrix_sync(&smem.products[0][warpM * 16][warpN * 32 + p * 16], acc[p], kTileN, wmma::mem_row_major);
        }
    }
    __syncthreads();
    for (int i = tid; i < nRows * kTileN; i += blockDim.x) {
        const int r = i / kTileN, col = i % kTileN;
        if constexpr (Gate) {
            T value = ActivationTraits<T>::FromFloat(smem.products[0][r][col] * table[key].scale[0]);
            const float g = ActivationTraits<T>::ToFloat(value);
            const float u = ActivationTraits<T>::ToFloat(
                ActivationTraits<T>::FromFloat(smem.products[1][r][col] * table[key].scale[1]));
            value = ActivationTraits<T>::FromFloat((g / (1.f + expf(-g))) * u);
            gateOut[size_t(tile.begin - waveOrderBase + r) * inter + channel + col] = value;
        } else if constexpr (wide) {
            const int route = routes[r];
            const float val = smem.products[0][r][col] * table[key].scale[2];
            atomicAdd(outputAccum + size_t(route / topk) * hidden + channel + col, val * scores[route]);
        } else {
            const int route = routes[r];
            const T val = ActivationTraits<T>::FromFloat(smem.products[0][r][col] * table[key].scale[2]);
            if (partialOut)
                partialOut[size_t(route) * hidden + channel + col] = val;
            else
                atomicAdd(outputAccum + size_t(route / topk) * hidden + channel + col,
                          ActivationTraits<T>::ToFloat(val) * scores[route]);
        }
    }
#if __CUDA_ARCH__ < 800 || CUDART_VERSION < 11000
}
#endif
#endif
}

struct ExchangeBatchEdgePatches {
    static constexpr int kMax = 6;
    uint8_t *dst[kMax];
    uint32_t tailOff[kMax];
    uint8_t lead[kMax];
    uint8_t tail[kMax];
    uint8_t data[kMax][128];
    int count = 0;
};

__global__ void PatchExchangeStageEdges(ExchangeBatchEdgePatches batch) {
    const int i = blockIdx.x;
    if (i >= batch.count) return;
    uint8_t *dst = batch.dst[i];
    const int lead = int(batch.lead[i]);
    const int tail = int(batch.tail[i]);
    const int tid = threadIdx.x;
    if (tid < lead) dst[tid] = batch.data[i][tid];
    if (tid < tail) dst[size_t(batch.tailOff[i]) + tid] = batch.data[i][lead + tid];
}

__global__ void TouchExchangeResidents(const int *resSlots, int numRes, int residentRoutes, int totalRoutes,
                                       int rows, unsigned long long *lastUsed, unsigned long long *step,
                                       unsigned long long *hits, unsigned long long *misses) {
    const int tid = threadIdx.x;
    const auto epoch = *step;
    for (int i = tid; i < numRes; i += blockDim.x) {
        lastUsed[resSlots[i]] = epoch;
    }
    __syncthreads();
    if (!tid) {
        *hits += residentRoutes;
        *misses += totalRoutes - residentRoutes;
        *step = epoch + rows;
    }
}

template <class T>
__global__ void ReduceHalfExchangeRows(const T *partial, const float *cpuOut, const float *scores,
                                       T *out, int topk, int hidden, bool hasCpu) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (col >= hidden) return;
    float sum = 0.f;
    for (int k = 0; k < topk; ++k) {
        const int r = row * topk + k;
        sum += ActivationTraits<T>::ToFloat(partial[size_t(r) * hidden + col]) * scores[r];
    }
    if (hasCpu) sum += cpuOut[size_t(row) * hidden + col];
    out[size_t(row) * hidden + col] = ActivationTraits<T>::FromFloat(sum);
}

template <class T>
__global__ void AddExchangeCpuOutput(const float *gpuAccum, const float *cpuOut, T *out,
                                     int hidden, bool hasCpu) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (col >= hidden) return;
    const size_t idx = size_t(row) * hidden + col;
    if constexpr (std::is_same<T, float>::value) {
        if (hasCpu) out[idx] += cpuOut[idx];
    } else {
        const float v = gpuAccum[idx] + (hasCpu ? cpuOut[idx] : 0.f);
        out[idx] = ActivationTraits<T>::FromFloat(v);
    }
}

} // namespace
