#pragma once
// Hopper SM90a fused online-softmax Flash-DSA prefill attention.
// Sixteen query heads reuse each gathered K/V tile via full-rate m64n16k16
// WGMMA with overlapped K/V global gathers, eliminating materialized score
// buffers and separate softmax/PV launches.
// For FP8 E4M3 KV caches, uses single-instruction FP8->FP16 conversion with
// per-head Q normalization and m64n16k16.f32.f16.f16 WGMMA (4x fewer
// conversion instructions and higher mantissa precision than BF16).
#include "devices/cuda/naive-n05-kv.cuh"
#include "devices/cuda/naive-n05-dsa.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <unordered_set>

namespace naive_dsa_sm90 {

using BF = __nv_bfloat16;
constexpr int kMaxBatchEntries = 16;

struct Entry {
    const BF *query;
    FastllmNaiveKV key, value;
    const int *indices;
    BF *output;
    int rowOffset, keys, topK, past, keyStride;
};

struct Batch {
    Entry entries[kMaxBatchEntries];
    int count = 0, rows = 0;
    __device__ __forceinline__ const Entry &Find(int row) const {
        int i = 0;
        while (i + 1 < count && row >= entries[i + 1].rowOffset) ++i;
        return entries[i];
    }
};

namespace detail {

constexpr int kHeads = 16;
constexpr int kTile = 64;
constexpr int kQkDim = 192;
constexpr int kValDim = 128;
constexpr int kThreads = 128;

// 128-byte swizzle inside 64-element (128B) slabs for 16-bit elements (FP16/BF16).
__device__ __forceinline__ int Offset64(int row, int col) {
    return (col >> 6) * (64 * 64) + row * 64 + ((col & 63) ^ ((row & 7) << 3));
}
__device__ __forceinline__ int Offset16(int row, int col) {
    return (col >> 6) * (16 * 64) + row * 64 + ((col & 63) ^ ((row & 7) << 3));
}

__device__ __forceinline__ unsigned long long DescK(const void *p) {
    return (((unsigned)__cvta_generic_to_shared(p) >> 4) & 0x3fffu) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ unsigned long long DescMN(const void *p) {
    return (((unsigned)__cvta_generic_to_shared(p) >> 4) & 0x3fffu) | (64ull << 32) | (1ull << 62);
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
template <bool Fp16>
__device__ __forceinline__ void Wgmma16_NN(float (&c)[8], unsigned long long a, unsigned long long b) {
    if constexpr (Fp16) {
        asm volatile("{.reg .pred p; setp.ne.b32 p, 1, 0; "
                     "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;}"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
                       "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                     : "l"(a), "l"(b));
    } else {
        asm volatile("{.reg .pred p; setp.ne.b32 p, 1, 0; "
                     "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;}"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
                       "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                     : "l"(a), "l"(b));
    }
}
template <bool Fp16>
__device__ __forceinline__ void Wgmma16_TN(float (&c)[8], unsigned long long a, unsigned long long b) {
    if constexpr (Fp16) {
        asm volatile("{.reg .pred p; setp.ne.b32 p, 1, 0; "
                     "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 1, 0;}"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
                       "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                     : "l"(a), "l"(b));
    } else {
        asm volatile("{.reg .pred p; setp.ne.b32 p, 1, 0; "
                     "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 1, 0;}"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
                       "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                     : "l"(a), "l"(b));
    }
}
#endif

struct alignas(1024) SmemLayout {
    uint16_t q[3 * 16 * 64];  //  6,144 B (FP16 when Fp8, BF16 otherwise)
    uint16_t k[3 * 64 * 64];  // 24,576 B
    uint16_t v[2 * 64 * 64];  // 16,384 B
    uint16_t p[16 * 64];      //  2,048 B
    int kPhys[2][kTile];      //    512 B
    int vPhys[2][kTile];      //    512 B
    float warpMax[16][4];     //    256 B (16 heads x 4 warps -> 1x LDS.128 per head!)
    float warpSum[16][4];     //    256 B (16 heads x 4 warps -> 1x LDS.128 per head!)
    float qScale[16];         //     64 B
};

static_assert(offsetof(SmemLayout, q) % 1024 == 0, "q alignment");
static_assert(offsetof(SmemLayout, k) % 1024 == 0, "k alignment");
static_assert(offsetof(SmemLayout, v) % 1024 == 0, "v alignment");
static_assert(offsetof(SmemLayout, p) % 1024 == 0, "p alignment");

// Symmetric 128-thread key resolution: warps 0-1 resolve K physical rows, warps 2-3 resolve V.
__device__ __forceinline__ int LoadNextKey(const Entry &e, int localRow, int first, int tid) {
    const int slot = first + (tid & 63);
    if (slot < e.topK) {
        const int raw = __ldg(e.indices + (size_t)localRow * e.topK + slot);
        if (raw >= 0 && raw < e.keys && raw <= e.past + localRow) return raw;
    }
    return -1;
}

__device__ __forceinline__ void StoreResolvedKey(const Entry &e, int key, int *kPhysDst, int *vPhysDst, int tid) {
    const int idx = tid & 63;
    if (tid < kTile) {
        kPhysDst[idx] = key >= 0 ? e.key.PhysicalRow(key) : -1;
    } else {
        vPhysDst[idx] = key >= 0 ? e.value.PhysicalRow(key) : -1;
    }
}

__device__ __forceinline__ void ResolveTileKeys(const Entry &e, int localRow, int first,
                                                int *kPhysDst, int *vPhysDst, int tid) {
    const int key = LoadNextKey(e, localRow, first, tid);
    StoreResolvedKey(e, key, kPhysDst, vPhysDst, tid);
}

// Single-instruction per-pair E4M3 -> FP16 conversion (exact for all finite E4M3).
__device__ __forceinline__ uint4 ConvertFp8x8ToFp16(uint2 packed) {
    __half2 h0 = __nv_cvt_fp8x2_to_halfraw2(packed.x, __NV_E4M3);
    __half2 h1 = __nv_cvt_fp8x2_to_halfraw2(packed.x >> 16, __NV_E4M3);
    __half2 h2 = __nv_cvt_fp8x2_to_halfraw2(packed.y, __NV_E4M3);
    __half2 h3 = __nv_cvt_fp8x2_to_halfraw2(packed.y >> 16, __NV_E4M3);
    return make_uint4(
        *reinterpret_cast<unsigned *>(&h0),
        *reinterpret_cast<unsigned *>(&h1),
        *reinterpret_cast<unsigned *>(&h2),
        *reinterpret_cast<unsigned *>(&h3));
}

__device__ __forceinline__ uint4 Ld128KV(const void *ptr) {
    return __ldg(reinterpret_cast<const uint4 *>(ptr));
}

__device__ __forceinline__ uint2 Ld64KV(const void *ptr) {
    return __ldg(reinterpret_cast<const uint2 *>(ptr));
}

struct Fp8KRegs {
    uint4 a[4];
    uint4 b0, b1;
};

__device__ __forceinline__ uint4 LoadFp8KeyVector(const uint8_t *base, int row, int stride, int col) {
    if (row < 0) return make_uint4(0, 0, 0, 0);
    const uint8_t *p = base + size_t(row) * stride + col;
    if ((stride & 15) == 0) return Ld128KV(p);
    const uint2 lo = Ld64KV(p), hi = Ld64KV(p + 8);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ void PrefetchKTileFp8(Fp8KRegs &regs, const FastllmNaiveKV &kv, const int *kPhys,
                                                 int keyStride, int kh, int tid) {
    const uint8_t *base = reinterpret_cast<const uint8_t *>(kv.base);
    const int headOff = kh * kQkDim;
    const int rA0 = tid >> 3;
    const int cA = (tid & 7) << 4;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int r = rA0 + (q << 4);
        regs.a[q] = LoadFp8KeyVector(base, kPhys[r], keyStride, headOff + cA);
    }
    const int rB0 = tid >> 2;
    const int cB = headOff + 128 + ((tid & 3) << 4);
    regs.b0 = LoadFp8KeyVector(base, kPhys[rB0], keyStride, cB);
    regs.b1 = LoadFp8KeyVector(base, kPhys[rB0 + 32], keyStride, cB);
}

__device__ __forceinline__ void StoreKTileFp8(uint16_t *kSmem, const Fp8KRegs &regs, int tid) {
    const int rA0 = tid >> 3;
    const int cA = (tid & 7) << 4;
    const bool oddSlabA = (tid & 4) != 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int r = rA0 + (q << 4);
        const uint4 lo = ConvertFp8x8ToFp16(make_uint2(regs.a[q].x, regs.a[q].y));
        const uint4 hi = ConvertFp8x8ToFp16(make_uint2(regs.a[q].z, regs.a[q].w));
        *reinterpret_cast<uint4 *>(kSmem + Offset64(r, cA + (oddSlabA ? 8 : 0))) = oddSlabA ? hi : lo;
        *reinterpret_cast<uint4 *>(kSmem + Offset64(r, cA + (oddSlabA ? 0 : 8))) = oddSlabA ? lo : hi;
    }
    const int rB0 = tid >> 2;
    const int rB1 = rB0 + 32;
    const int cB = 128 + ((tid & 3) << 4);
    *reinterpret_cast<uint4 *>(kSmem + Offset64(rB0, cB)) = ConvertFp8x8ToFp16(make_uint2(regs.b0.x, regs.b0.y));
    *reinterpret_cast<uint4 *>(kSmem + Offset64(rB0, cB + 8)) = ConvertFp8x8ToFp16(make_uint2(regs.b0.z, regs.b0.w));
    *reinterpret_cast<uint4 *>(kSmem + Offset64(rB1, cB)) = ConvertFp8x8ToFp16(make_uint2(regs.b1.x, regs.b1.y));
    *reinterpret_cast<uint4 *>(kSmem + Offset64(rB1, cB + 8)) = ConvertFp8x8ToFp16(make_uint2(regs.b1.z, regs.b1.w));
}

template <bool Fp8>
__device__ __forceinline__ void LoadKTile(uint16_t *kSmem, const FastllmNaiveKV &kv, const int *kPhys,
                                          int keyStride, int kh, int tid) {
    if constexpr (Fp8) {
        Fp8KRegs regs;
        PrefetchKTileFp8(regs, kv, kPhys, keyStride, kh, tid);
        StoreKTileFp8(kSmem, regs, tid);
    } else {
        const uint8_t *base = reinterpret_cast<const uint8_t *>(kv.base);
        const int headOff = kh * kQkDim;
        const int rBase = tid >> 3;
        const int cInSlab = (tid & 7) << 3;
        uint4 vecs[12];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = rBase + (q << 4);
            const int phys = kPhys[r];
            const BF *rowPtr = phys >= 0 ? (reinterpret_cast<const BF *>(base) + (size_t)phys * keyStride + headOff + cInSlab) : nullptr;
#pragma unroll
            for (int slab = 0; slab < 3; ++slab) {
                vecs[q * 3 + slab] = rowPtr ? Ld128KV(rowPtr + (slab << 6)) : make_uint4(0, 0, 0, 0);
            }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = rBase + (q << 4);
#pragma unroll
            for (int slab = 0; slab < 3; ++slab) {
                *reinterpret_cast<uint4 *>(kSmem + Offset64(r, (slab << 6) + cInSlab)) = vecs[q * 3 + slab];
            }
        }
    }
}

template <bool Fp8>
__device__ __forceinline__ void LoadVTileAndResolve(uint16_t *vSmem, const Entry &e, int localRow,
                                                    const int *vPhys, int valStride, int kh,
                                                    bool hasNext, int nextFirst, int *kPhysNext, int *vPhysNext, int tid) {
    const uint8_t *base = reinterpret_cast<const uint8_t *>(e.value.base);
    const int headOff = kh * kValDim;
    // Issue next tile TopK index load BEFORE V gathers so both travel through L2 concurrently.
    const int nextKey = hasNext ? LoadNextKey(e, localRow, nextFirst, tid) : -1;
    if constexpr (Fp8) {
        const int r0 = tid >> 3;
        const int c16 = (tid & 7) << 4;
        const bool oddSlab = (tid & 4) != 0;
        uint4 raw[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = r0 + (q << 4);
            const int phys = vPhys[r];
            if (phys >= 0) {
                const uint8_t *ptr = base + (size_t)phys * valStride + headOff + c16;
                raw[q] = Ld128KV(ptr);
            } else {
                raw[q] = make_uint4(0, 0, 0, 0);
            }
        }
        // Resolve next tile page-table entries while V loads return from L2.
        if (hasNext) {
            StoreResolvedKey(e, nextKey, kPhysNext, vPhysNext, tid);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = r0 + (q << 4);
            const uint4 lo = ConvertFp8x8ToFp16(make_uint2(raw[q].x, raw[q].y));
            const uint4 hi = ConvertFp8x8ToFp16(make_uint2(raw[q].z, raw[q].w));
            *reinterpret_cast<uint4 *>(vSmem + Offset64(r, c16 + (oddSlab ? 8 : 0))) = oddSlab ? hi : lo;
            *reinterpret_cast<uint4 *>(vSmem + Offset64(r, c16 + (oddSlab ? 0 : 8))) = oddSlab ? lo : hi;
        }
    } else {
        const int rBase = tid >> 3;
        const int cInSlab = (tid & 7) << 3;
        uint4 vecs[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = rBase + (q << 4);
            const int phys = vPhys[r];
            const BF *rowPtr = phys >= 0 ? (reinterpret_cast<const BF *>(base) + (size_t)phys * valStride + headOff + cInSlab) : nullptr;
#pragma unroll
            for (int slab = 0; slab < 2; ++slab) {
                vecs[q * 2 + slab] = rowPtr ? Ld128KV(rowPtr + (slab << 6)) : make_uint4(0, 0, 0, 0);
            }
        }
        if (hasNext) {
            StoreResolvedKey(e, nextKey, kPhysNext, vPhysNext, tid);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = rBase + (q << 4);
#pragma unroll
            for (int slab = 0; slab < 2; ++slab) {
                *reinterpret_cast<uint4 *>(vSmem + Offset64(r, (slab << 6) + cInSlab)) = vecs[q * 2 + slab];
            }
        }
    }
}

template <bool Fp8>
__global__ __launch_bounds__(kThreads, 4) void FlashPrefillKernel(
        const __grid_constant__ Batch batch, const float *sink, int heads, int kvHeads) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    extern __shared__ __align__(1024) unsigned char rawSmem[];
    auto &s = *reinterpret_cast<SmemLayout *>(rawSmem);

    const int globalRow = blockIdx.x;
    const int headGroup = blockIdx.y;
    const int h0 = headGroup * kHeads;
    const int kh = h0 / (heads / kvHeads);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const Entry &e = batch.Find(globalRow);
    const int localRow = globalRow - e.rowOffset;
    const int valStride = kvHeads * kValDim;

    // Load Q[16][192] once into swizzled SMEM.
    // For Fp8 (FP16 WGMMA), normalize each Q head to maxAbs <= 64.0 so FP16
    // stays in FP16 range, and fold the per-head scale into the dot product.
    const BF *qBase = e.query + ((size_t)localRow * heads + h0) * kQkDim;
    if constexpr (Fp8) {
        // 16 heads * 8 threads/head = 128 threads; each thread handles 24 cols (3 uint4).
        const int qh = tid >> 3;
        const int qt = tid & 7;
        uint4 qv[3];
        float mx = 0.0f;
#pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int c8 = (it * 8 + qt) * 8;
            qv[it] = *reinterpret_cast<const uint4 *>(qBase + qh * kQkDim + c8);
            const BF *b = reinterpret_cast<const BF *>(&qv[it]);
#pragma unroll
            for (int u = 0; u < 8; ++u) mx = fmaxf(mx, fabsf(__bfloat162float(b[u])));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        const float scale = fmaxf(mx * (1.0f / 64.0f), 0x1p-120f);
        const float invScale = 1.0f / scale;
        if (qt == 0) s.qScale[qh] = scale;
#pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int c8 = (it * 8 + qt) * 8;
            const BF *b = reinterpret_cast<const BF *>(&qv[it]);
            __half2 hp[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                hp[u] = __floats2half2_rn(__bfloat162float(b[u * 2]) * invScale,
                                          __bfloat162float(b[u * 2 + 1]) * invScale);
            }
            *reinterpret_cast<uint4 *>(s.q + Offset16(qh, c8)) = *reinterpret_cast<const uint4 *>(hp);
        }
    } else {
#pragma unroll
        for (int it = 0; it < 3; ++it) {
            const int idx = it * kThreads + tid;
            const int h = idx / 24;
            const int c8 = (idx - h * 24) * 8;
            *reinterpret_cast<uint4 *>(s.q + Offset16(h, c8)) =
                *reinterpret_cast<const uint4 *>(qBase + h * kQkDim + c8);
        }
    }

    // Fast path for activeCount: if the last TopK slot is valid, all slots are active.
    const int lastSlotRaw = e.indices[(size_t)localRow * e.topK + e.topK - 1];
    int activeCount = e.topK;
    if (!(lastSlotRaw >= 0 && lastSlotRaw < e.keys && lastSlotRaw <= e.past + localRow)) {
        int lastValid = 0;
        for (int slot = tid; slot < e.topK; slot += kThreads) {
            const int raw = e.indices[(size_t)localRow * e.topK + slot];
            if (raw >= 0 && raw < e.keys && raw <= e.past + localRow) lastValid = slot + 1;
        }
#pragma unroll
        for (int step = 16; step > 0; step >>= 1)
            lastValid = max(lastValid, __shfl_xor_sync(0xffffffffu, lastValid, step));
        if (lane == 0) s.kPhys[0][warp] = lastValid;
        __syncthreads();
        activeCount = max(max(s.kPhys[0][0], s.kPhys[0][1]), max(s.kPhys[0][2], s.kPhys[0][3]));
        __syncthreads();
    } else if constexpr (Fp8) {
        // Ensure s.qScale is visible across warps before reading qkScale.
        __syncthreads();
    }

    const int row0 = warp * 16 + (lane >> 2);
    const int row1 = row0 + 8;
    const int col = (lane & 3) * 2;
    const int hIdx[4] = {col, col + 1, col + 8, col + 9};

    constexpr float kLog2E = 1.44269504088896340736f;
    const float baseScale = rsqrtf(float(kQkDim)) * kLog2E;
    float qkScale[4];
    float mHead[4], lHead[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        qkScale[j] = Fp8 ? (s.qScale[hIdx[j]] * baseScale) : baseScale;
        mHead[j] = sink ? (sink[h0 + hIdx[j]] * kLog2E) : -INFINITY;
        lHead[j] = sink ? 1.0f : 0.0f;
    }

    float o[2][8] = {};

    const int numTiles = (activeCount + kTile - 1) / kTile;
    if (numTiles > 0) {
        int cur = 0;
        ResolveTileKeys(e, localRow, 0, s.kPhys[0], s.vPhys[0], tid);
        __syncthreads();
        LoadKTile<Fp8>(s.k, e.key, s.kPhys[0], e.keyStride, kh, tid);
        __syncthreads();

        for (int tile = 0; tile < numTiles; ++tile) {
            const int next = cur ^ 1;
            const bool hasNext = (tile + 1 < numTiles);

            // 1. Issue QK WGMMA: S[64][16] = K[64][192] * Q^T[192][16].
            float sc[8] = {};
            asm volatile("fence.proxy.async.shared::cta; wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
            for (int d = 0; d < kQkDim; d += 16) {
                Wgmma16_NN<Fp8>(sc,
                                DescK(s.k + (d >> 6) * 4096 + (d & 63)),
                                DescK(s.q + (d >> 6) * 1024 + (d & 63)));
            }
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");

            // 2. Overlap V[tile] gather + symmetric 128-thread next-tile key resolution with QK WGMMA.
            LoadVTileAndResolve<Fp8>(s.v, e, localRow, s.vPhys[cur], valStride, kh,
                                     hasNext, (tile + 1) * kTile, s.kPhys[next], s.vPhys[next], tid);

            // 3. Wait for QK WGMMA, compute register online softmax, store P[16][64].
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");

            const bool v0 = (s.kPhys[cur][row0] >= 0);
            const bool v1 = (s.kPhys[cur][row1] >= 0);
            float sr0[4] = {
                v0 ? sc[0] * qkScale[0] : -INFINITY,
                v0 ? sc[1] * qkScale[1] : -INFINITY,
                v0 ? sc[4] * qkScale[2] : -INFINITY,
                v0 ? sc[5] * qkScale[3] : -INFINITY
            };
            float sr1[4] = {
                v1 ? sc[2] * qkScale[0] : -INFINITY,
                v1 ? sc[3] * qkScale[1] : -INFINITY,
                v1 ? sc[6] * qkScale[2] : -INFINITY,
                v1 ? sc[7] * qkScale[3] : -INFINITY
            };

            float wMax[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float mx = fmaxf(sr0[j], sr1[j]);
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
                wMax[j] = mx;
            }
            if (lane < 4) {
                s.warpMax[hIdx[0]][warp] = wMax[0];
                s.warpMax[hIdx[1]][warp] = wMax[1];
                s.warpMax[hIdx[2]][warp] = wMax[2];
                s.warpMax[hIdx[3]][warp] = wMax[3];
            }
            __syncthreads();

            // Lanes 0..15 each load all 4 warp maxima for one head in a single conflict-free LDS.128.
            float headMax = -INFINITY;
            if (lane < kHeads) {
                const float4 vm = *reinterpret_cast<const float4 *>(s.warpMax[lane]);
                headMax = fmaxf(fmaxf(vm.x, vm.y), fmaxf(vm.z, vm.w));
            }
            float alpha[4];
            float wSum[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int hj = hIdx[j];
                const float tm = __shfl_sync(0xffffffffu, headMax, hj);
                const float mOld = mHead[j];
                const float mNew = fmaxf(mOld, tm);
                const float mSafe = (mNew == -INFINITY) ? 0.0f : mNew;
                alpha[j] = exp2f(mOld - mSafe);
                mHead[j] = mNew;
                const float p0 = exp2f(sr0[j] - mSafe);
                const float p1 = exp2f(sr1[j] - mSafe);
                // Pair adjacent rows (lane ^ 4) into a single conflict-free 32-bit SMEM store.
                const bool oddRow = (lane & 4) != 0;
                const float p0Other = __shfl_xor_sync(0xffffffffu, p0, 4);
                const float p1Other = __shfl_xor_sync(0xffffffffu, p1, 4);
                const float a = oddRow ? p1Other : p0;
                const float b = oddRow ? p1 : p0Other;
                const int storeRow = oddRow ? (row1 - 1) : row0;
                if constexpr (Fp8) {
                    *reinterpret_cast<__half2 *>(s.p + Offset16(hj, storeRow)) = __floats2half2_rn(a, b);
                } else {
                    *reinterpret_cast<__nv_bfloat162 *>(s.p + Offset16(hj, storeRow)) = __floats2bfloat162_rn(a, b);
                }
                float sm = p0 + p1;
                sm += __shfl_xor_sync(0xffffffffu, sm, 4);
                sm += __shfl_xor_sync(0xffffffffu, sm, 8);
                sm += __shfl_xor_sync(0xffffffffu, sm, 16);
                wSum[j] = sm;
            }
            if (lane < 4) {
                s.warpSum[hIdx[0]][warp] = wSum[0];
                s.warpSum[hIdx[1]][warp] = wSum[1];
                s.warpSum[hIdx[2]][warp] = wSum[2];
                s.warpSum[hIdx[3]][warp] = wSum[3];
            }

            // Issue next-tile FP8 K global gathers early so L2 latency hides behind alpha rescale + sync + PV WGMMA.
            Fp8KRegs nextKRegs;
            if constexpr (Fp8) {
                if (hasNext) {
                    PrefetchKTileFp8(nextKRegs, e.key, s.kPhys[next], e.keyStride, kh, tid);
                }
            }

            // Rescale output accumulators by alpha.
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                o[half][0] *= alpha[0]; o[half][2] *= alpha[0];
                o[half][1] *= alpha[1]; o[half][3] *= alpha[1];
                o[half][4] *= alpha[2]; o[half][6] *= alpha[2];
                o[half][5] *= alpha[3]; o[half][7] *= alpha[3];
            }
            __syncthreads();

            float headSum = 0.0f;
            if (lane < kHeads) {
                const float4 vs = *reinterpret_cast<const float4 *>(s.warpSum[lane]);
                headSum = (vs.x + vs.y) + (vs.z + vs.w);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float tileSum = __shfl_sync(0xffffffffu, headSum, hIdx[j]);
                lHead[j] = lHead[j] * alpha[j] + tileSum;
            }

            // 4. Issue PV WGMMA: O^T[128][16] += V^T[128][64] * P^T[64][16].
            asm volatile("fence.proxy.async.shared::cta; wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
            for (int k = 0; k < kTile; k += 16) {
                const unsigned long long bp = DescK(s.p + k);
                Wgmma16_TN<Fp8>(o[0], DescMN(s.v + k * 64), bp);
                Wgmma16_TN<Fp8>(o[1], DescMN(s.v + 4096 + k * 64), bp);
            }
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");

            // 5. Overlap next tile K conversion+store (or BF16 gather) with PV WGMMA.
            if (hasNext) {
                if constexpr (Fp8) {
                    StoreKTileFp8(s.k, nextKRegs, tid);
                } else {
                    LoadKTile<false>(s.k, e.key, s.kPhys[next], e.keyStride, kh, tid);
                }
            }

            // 6. Wait for PV WGMMA and sync before next tile overwrites V/P.
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
            __syncthreads();
            cur = next;
        }
    }

    // Final normalization and output store.
    const float inv[4] = {
        lHead[0] > 0.0f ? 1.0f / lHead[0] : 0.0f,
        lHead[1] > 0.0f ? 1.0f / lHead[1] : 0.0f,
        lHead[2] > 0.0f ? 1.0f / lHead[2] : 0.0f,
        lHead[3] > 0.0f ? 1.0f / lHead[3] : 0.0f,
    };
    BF *outBase = e.output + ((size_t)localRow * heads + h0) * kValDim;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int d0 = half * 64 + row0;
        const int d1 = half * 64 + row1;
        outBase[hIdx[0] * kValDim + d0] = __float2bfloat16_rn(o[half][0] * inv[0]);
        outBase[hIdx[1] * kValDim + d0] = __float2bfloat16_rn(o[half][1] * inv[1]);
        outBase[hIdx[0] * kValDim + d1] = __float2bfloat16_rn(o[half][2] * inv[0]);
        outBase[hIdx[1] * kValDim + d1] = __float2bfloat16_rn(o[half][3] * inv[1]);
        outBase[hIdx[2] * kValDim + d0] = __float2bfloat16_rn(o[half][4] * inv[2]);
        outBase[hIdx[3] * kValDim + d0] = __float2bfloat16_rn(o[half][5] * inv[3]);
        outBase[hIdx[2] * kValDim + d1] = __float2bfloat16_rn(o[half][6] * inv[2]);
        outBase[hIdx[3] * kValDim + d1] = __float2bfloat16_rn(o[half][7] * inv[3]);
    }
#endif
}

inline bool PrepareKernel(bool fp8) {
    static thread_local std::unordered_set<int> readyFp8, readyBf16;
    const int dev = FastllmCudaGetDevice();
    auto &set = fp8 ? readyFp8 : readyBf16;
    if (set.count(dev)) return true;
    if (FastllmCudaGraphIsCapturingFast()) return false;
    auto err = fp8
        ? cudaFuncSetAttribute(FlashPrefillKernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(SmemLayout))
        : cudaFuncSetAttribute(FlashPrefillKernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(SmemLayout));
    if (err != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    set.insert(dev);
    return true;
}

} // namespace detail

inline bool LaunchFlashPrefill(const Batch &batch, bool fp8, const float *sink, int heads, int kvHeads) {
    if (batch.count <= 0 || batch.rows <= 0 || FastllmCudaRuntimeArch() != 90) return false;
    if (!detail::PrepareKernel(fp8)) return false;
    const dim3 grid(batch.rows, heads / detail::kHeads);
    constexpr size_t smem = sizeof(detail::SmemLayout);
    if (fp8) {
        detail::FlashPrefillKernel<true><<<grid, detail::kThreads, smem, cudaStreamPerThread>>>(
            batch, sink, heads, kvHeads);
    } else {
        detail::FlashPrefillKernel<false><<<grid, detail::kThreads, smem, cudaStreamPerThread>>>(
            batch, sink, heads, kvHeads);
    }
    return cudaGetLastError() == cudaSuccess;
}

// =========================================================================
// Hopper SM90a Flash-DSA Decode / Speculative Verification (FP8 KV)
// =========================================================================
constexpr int kDecodeBatchLimit =
    ((CUDART_VERSION >= 12010 ? 32764 : 4096) - 160) / sizeof(FastllmNaiveDSARow);
struct DecodeBatch {
    FastllmNaiveDSARow rows[kDecodeBatchLimit];
};
static_assert(sizeof(DecodeBatch) + 160 <= (CUDART_VERSION >= 12010 ? 32764 : 4096),
              "DecodeBatch exceeds CUDA kernel parameter limit");

namespace detail {

__device__ __forceinline__ int LoadDecodeKey(const FastllmNaiveDSARow &r, int len, int n, int first, int tid) {
    const int slot = first + (tid & 63);
    if (slot < n) {
        const int raw = r.indices ? __ldg(r.indices + slot) : slot;
        if (raw >= 0 && raw < len) return raw;
    }
    return -1;
}

__device__ __forceinline__ void StoreDecodeResolvedKey(const FastllmNaiveDSARow &r, int key,
                                                       int *kPhysDst, int *vPhysDst, int tid) {
    const int idx = tid & 63;
    if (tid < kTile) {
        kPhysDst[idx] = key >= 0 ? FastllmNaivePhysicalRow(r, key, false) : -1;
    } else {
        vPhysDst[idx] = key >= 0 ? FastllmNaivePhysicalRow(r, key, true) : -1;
    }
}

__device__ __forceinline__ void ResolveDecodeTileKeys(const FastllmNaiveDSARow &r, int len, int n, int first,
                                                      int *kPhysDst, int *vPhysDst, int tid) {
    const int key = LoadDecodeKey(r, len, n, first, tid);
    StoreDecodeResolvedKey(r, key, kPhysDst, vPhysDst, tid);
}

__device__ __forceinline__ void PrefetchKTileFp8Base(Fp8KRegs &regs, const uint8_t *base, const int *kPhys,
                                                     int keyStride, int kh, int tid) {
    const int headOff = kh * kQkDim;
    const int rA0 = tid >> 3;
    const int cA = (tid & 7) << 4;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int r = rA0 + (q << 4);
        regs.a[q] = LoadFp8KeyVector(base, kPhys[r], keyStride, headOff + cA);
    }
    const int rB0 = tid >> 2;
    const int cB = headOff + 128 + ((tid & 3) << 4);
    regs.b0 = LoadFp8KeyVector(base, kPhys[rB0], keyStride, cB);
    regs.b1 = LoadFp8KeyVector(base, kPhys[rB0 + 32], keyStride, cB);
}

__device__ __forceinline__ void LoadVTileFp8AndResolveDecode(
        uint16_t *vSmem, const FastllmNaiveDSARow &r, int len, int n,
        const int *vPhys, int valStride, int kh,
        bool hasNext, int nextFirst, int *kPhysNext, int *vPhysNext, int tid) {
    const uint8_t *base = reinterpret_cast<const uint8_t *>(r.value);
    const int headOff = kh * kValDim;
    const int nextKey = hasNext ? LoadDecodeKey(r, len, n, nextFirst, tid) : -1;
    const int r0 = tid >> 3;
    const int c16 = (tid & 7) << 4;
    const bool oddSlab = (tid & 4) != 0;
    uint4 raw[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int row = r0 + (q << 4);
        const int phys = vPhys[row];
        if (phys >= 0) {
            raw[q] = Ld128KV(base + (size_t)phys * valStride + headOff + c16);
        } else {
            raw[q] = make_uint4(0, 0, 0, 0);
        }
    }
    if (hasNext) {
        StoreDecodeResolvedKey(r, nextKey, kPhysNext, vPhysNext, tid);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int row = r0 + (q << 4);
        const uint4 lo = ConvertFp8x8ToFp16(make_uint2(raw[q].x, raw[q].y));
        const uint4 hi = ConvertFp8x8ToFp16(make_uint2(raw[q].z, raw[q].w));
        *reinterpret_cast<uint4 *>(vSmem + Offset64(row, c16 + (oddSlab ? 8 : 0))) = oddSlab ? hi : lo;
        *reinterpret_cast<uint4 *>(vSmem + Offset64(row, c16 + (oddSlab ? 0 : 8))) = oddSlab ? lo : hi;
    }
}

__device__ __forceinline__ int Offset8_128(int row, int col) {
    return row * 128 + ((col & 127) ^ ((row & 7) << 4));
}

__device__ __forceinline__ void CpAsync16CgZ(void *dst, const void *src, bool valid) {
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    int srcBytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(a), "l"(src), "r"(srcBytes) : "memory");
}

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void WgmmaFp8_NN(float (&c)[8], unsigned long long a, unsigned long long b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, 1, 1, 1;"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]),
                   "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "l"(a), "l"(b));
}
#endif

struct alignas(1024) SmemDecodeExactFp8 {
    uint8_t q0_hi[16 * 128];
    uint8_t q1_hi[16 * 128];
    uint8_t q0_lo[16 * 128];
    uint8_t q1_lo[16 * 128];
    alignas(1024) uint8_t k0[64 * 128];
    alignas(1024) uint8_t k1[64 * 128];
    alignas(1024) uint16_t v[2 * 64 * 64];
    alignas(1024) uint16_t p[16 * 64];
    int kPhys[2][kTile];
    int vPhys[2][kTile];
    float warpMax[16][4];
    float warpSum[16][4];
    float qScaleHi[16];
    float qScaleLo[16];
};

static_assert(offsetof(SmemDecodeExactFp8, q0_hi) % 1024 == 0, "q0_hi alignment");
static_assert(offsetof(SmemDecodeExactFp8, k0) % 1024 == 0, "k0 alignment");
static_assert(offsetof(SmemDecodeExactFp8, k1) % 1024 == 0, "k1 alignment");
static_assert(offsetof(SmemDecodeExactFp8, v) % 1024 == 0, "v alignment");
static_assert(offsetof(SmemDecodeExactFp8, p) % 1024 == 0, "p alignment");

__device__ __forceinline__ void LoadKTileFp8CpAsync(
        uint8_t *k0Smem, uint8_t *k1Smem, const uint8_t *keyBase,
        const int *kPhys, int keyStride, int kh, int tid) {
    const int headOff = kh * kQkDim;
    const int rA0 = tid >> 3, cA = (tid & 7) << 4;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int r = rA0 + (q << 4);
        const int phys = kPhys[r];
        const void *src = phys >= 0 ? (keyBase + (size_t)phys * keyStride + headOff + cA) : keyBase;
        CpAsync16CgZ(k0Smem + Offset8_128(r, cA), src, phys >= 0);
    }
    const int cB = (tid & 3) << 4;
    const int rB0 = ((tid >> 3) & 3) | (tid & 4) | ((tid >> 5) << 3);
    const int rB1 = rB0 + 32;
    const int pB0 = kPhys[rB0], pB1 = kPhys[rB1];
    CpAsync16CgZ(k1Smem + Offset8_128(rB0, cB),
                 pB0 >= 0 ? (keyBase + (size_t)pB0 * keyStride + headOff + 128 + cB) : keyBase, pB0 >= 0);
    CpAsync16CgZ(k1Smem + Offset8_128(rB1, cB),
                 pB1 >= 0 ? (keyBase + (size_t)pB1 * keyStride + headOff + 128 + cB) : keyBase, pB1 >= 0);
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <bool Split>
__global__ __launch_bounds__(kThreads, 4) void FlashDecodeFp8Kernel(
        const BF *__restrict__ query,
        const __grid_constant__ DecodeBatch batch,
        const float *__restrict__ sink,
        BF *__restrict__ output,
        float *__restrict__ partial,
        int heads, int kvHeads, int splits) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    extern __shared__ __align__(1024) unsigned char rawSmem[];
    auto &s = *reinterpret_cast<SmemDecodeExactFp8 *>(rawSmem);

    const int headGroup = blockIdx.x;
    const int row = blockIdx.y;
    const int split = Split ? blockIdx.z : 0;
    const int h0 = headGroup * kHeads;
    const int kh = h0 / (heads / kvHeads);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const auto r = FastllmNaiveResolveDSARow(batch.rows[row]);
    if (r.liveKeys && *r.liveKeys <= 0) {
        if constexpr (!Split) {
            BF *outBase = output + ((size_t)row * heads + h0) * kValDim;
            for (int i = tid; i < kHeads * kValDim; i += kThreads) outBase[i] = __float2bfloat16(0.f);
        } else {
            if (tid < kHeads) {
                float *pBase = partial + (((size_t)row * heads + h0 + tid) * splits + split) * 130;
                pBase[128] = -INFINITY;
                pBase[129] = 0.0f;
            }
        }
        return;
    }

    const int len = max(0, min(r.capacity, r.liveKeys ? *r.liveKeys : r.length));
    const int n = r.indices ? r.selectedCount : len;
    const int valStride = kvHeads * kValDim;

    // Exact 2-term FP8 E4M3 split of BF16 Q into swizzled SMEM (preserves full 7-bit BF16 mantissa).
    const BF *qBase = query + ((size_t)row * heads + h0) * kQkDim;
    {
        const int qh = tid >> 3, qt = tid & 7;
        float fq[3][8];
        float mx = 0.0f;
#pragma unroll
        for (int it = 0; it < 3; ++it) {
            const uint4 qv = *reinterpret_cast<const uint4 *>(qBase + qh * kQkDim + (it * 8 + qt) * 8);
            const BF *b = reinterpret_cast<const BF *>(&qv);
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                fq[it][u] = __bfloat162float(b[u]);
                mx = fmaxf(mx, fabsf(fq[it][u]));
            }
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
        const float scHi = fmaxf(mx * (1.0f / 448.0f), 0x1p-120f);
        const float invHi = 1.0f / scHi;
        if (qt == 0) s.qScaleHi[qh] = scHi;

        float res[3][8];
        float rmx = 0.0f;
        auto packHi = [&](int it) -> uint2 {
            unsigned p[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float a = fq[it][u * 2], b = fq[it][u * 2 + 1];
                p[u] = __nv_cvt_float2_to_fp8x2(make_float2(a * invHi, b * invHi), __NV_SATFINITE, __NV_E4M3);
                const __half2 h2 = __nv_cvt_fp8x2_to_halfraw2(p[u], __NV_E4M3);
                const float2 f2 = __half22float2(h2);
                res[it][u * 2]     = a - f2.x * scHi;
                res[it][u * 2 + 1] = b - f2.y * scHi;
                rmx = fmaxf(rmx, fmaxf(fabsf(res[it][u * 2]), fabsf(res[it][u * 2 + 1])));
            }
            return make_uint2(p[0] | (p[1] << 16), p[2] | (p[3] << 16));
        };
        *reinterpret_cast<uint2 *>(s.q0_hi + Offset8_128(qh, qt * 8))      = packHi(0);
        *reinterpret_cast<uint2 *>(s.q0_hi + Offset8_128(qh, 64 + qt * 8)) = packHi(1);
        *reinterpret_cast<uint2 *>(s.q1_hi + Offset8_128(qh, qt * 8))      = packHi(2);

        rmx = fmaxf(rmx, __shfl_xor_sync(0xffffffffu, rmx, 1));
        rmx = fmaxf(rmx, __shfl_xor_sync(0xffffffffu, rmx, 2));
        rmx = fmaxf(rmx, __shfl_xor_sync(0xffffffffu, rmx, 4));
        const float scLo = fmaxf(rmx * (1.0f / 448.0f), 0x1p-120f);
        const float invLo = 1.0f / scLo;
        if (qt == 0) s.qScaleLo[qh] = scLo;
        auto packLo = [&](int it) -> uint2 {
            unsigned p[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                p[u] = __nv_cvt_float2_to_fp8x2(
                    make_float2(res[it][u * 2] * invLo, res[it][u * 2 + 1] * invLo),
                    __NV_SATFINITE, __NV_E4M3);
            }
            return make_uint2(p[0] | (p[1] << 16), p[2] | (p[3] << 16));
        };
        *reinterpret_cast<uint2 *>(s.q0_lo + Offset8_128(qh, qt * 8))      = packLo(0);
        *reinterpret_cast<uint2 *>(s.q0_lo + Offset8_128(qh, 64 + qt * 8)) = packLo(1);
        *reinterpret_cast<uint2 *>(s.q1_lo + Offset8_128(qh, qt * 8))      = packLo(2);
    }

    int activeCount = n;
    if (r.indices && n > 0) {
        const int lastRaw = __ldg(r.indices + n - 1);
        if (!(lastRaw >= 0 && lastRaw < len)) {
            int lastValid = 0;
            for (int slot = tid; slot < n; slot += kThreads) {
                const int raw = __ldg(r.indices + slot);
                if (raw >= 0 && raw < len) lastValid = slot + 1;
            }
#pragma unroll
            for (int step = 16; step > 0; step >>= 1)
                lastValid = max(lastValid, __shfl_xor_sync(0xffffffffu, lastValid, step));
            if (lane == 0) s.kPhys[0][warp] = lastValid;
            __syncthreads();
            activeCount = max(max(s.kPhys[0][0], s.kPhys[0][1]), max(s.kPhys[0][2], s.kPhys[0][3]));
            __syncthreads();
        } else {
            __syncthreads();
        }
    } else {
        __syncthreads();
    }

    const int row0 = warp * 16 + (lane >> 2);
    const int row1 = row0 + 8;
    const int col = (lane & 3) * 2;
    const int hIdx[4] = {col, col + 1, col + 8, col + 9};

    constexpr float kLog2E = 1.44269504088896340736f;
    const float baseScale = rsqrtf(float(kQkDim)) * kLog2E;
    float qkHi[4], qkLo[4];
    float mHead[4], lHead[4];
    const bool applySink = (!Split || split == 0) && (sink != nullptr);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        qkHi[j] = s.qScaleHi[hIdx[j]] * baseScale;
        qkLo[j] = s.qScaleLo[hIdx[j]] * baseScale;
        mHead[j] = applySink ? (sink[h0 + hIdx[j]] * kLog2E) : -INFINITY;
        lHead[j] = applySink ? 1.0f : 0.0f;
    }

    float o[2][8] = {};

    const int numTiles = (activeCount + kTile - 1) / kTile;
    const int tilesPerSplit = Split ? (numTiles + splits - 1) / splits : numTiles;
    const int tileStart = Split ? split * tilesPerSplit : 0;
    const int tileEnd = Split ? min(numTiles, tileStart + tilesPerSplit) : numTiles;

    if (tileStart < tileEnd) {
        const uint8_t *keyBase = reinterpret_cast<const uint8_t *>(r.key);
        const uint8_t *valBase = reinterpret_cast<const uint8_t *>(r.value);
        const int vHeadOff = kh * kValDim;
        const int vR0 = tid >> 3, vC16 = (tid & 7) << 4;
        const bool vOddSlab = (tid & 4) != 0;
        int cur = 0;
        ResolveDecodeTileKeys(r, len, n, tileStart * kTile, s.kPhys[0], s.vPhys[0], tid);
        __syncthreads();
        LoadKTileFp8CpAsync(s.k0, s.k1, keyBase, s.kPhys[0], r.keyStride, kh, tid);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        for (int tile = tileStart; tile < tileEnd; ++tile) {
            const int next = cur ^ 1;
            const bool hasNext = (tile + 1 < tileEnd);

            // 1. Issue 2-term native FP8 QK WGMMA directly on raw FP8 K in SMEM.
            float scHi[8] = {}, scLo[8] = {};
            asm volatile("fence.proxy.async.shared::cta; wgmma.fence.sync.aligned;" ::: "memory");
            WgmmaFp8_NN(scHi, DescK(s.k0 + 0),  DescK(s.q0_hi + 0));
            WgmmaFp8_NN(scHi, DescK(s.k0 + 32), DescK(s.q0_hi + 32));
            WgmmaFp8_NN(scHi, DescK(s.k0 + 64), DescK(s.q0_hi + 64));
            WgmmaFp8_NN(scHi, DescK(s.k0 + 96), DescK(s.q0_hi + 96));
            WgmmaFp8_NN(scHi, DescK(s.k1 + 0),  DescK(s.q1_hi + 0));
            WgmmaFp8_NN(scHi, DescK(s.k1 + 32), DescK(s.q1_hi + 32));
            WgmmaFp8_NN(scLo, DescK(s.k0 + 0),  DescK(s.q0_lo + 0));
            WgmmaFp8_NN(scLo, DescK(s.k0 + 32), DescK(s.q0_lo + 32));
            WgmmaFp8_NN(scLo, DescK(s.k0 + 64), DescK(s.q0_lo + 64));
            WgmmaFp8_NN(scLo, DescK(s.k0 + 96), DescK(s.q0_lo + 96));
            WgmmaFp8_NN(scLo, DescK(s.k1 + 0),  DescK(s.q1_lo + 0));
            WgmmaFp8_NN(scLo, DescK(s.k1 + 32), DescK(s.q1_lo + 32));
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");

            // 2. Issue V[tile] __ldcg into registers + resolve next tile keys during QK WGMMA (defer V convert).
            const int nextKey = hasNext ? LoadDecodeKey(r, len, n, (tile + 1) * kTile, tid) : -1;
            uint4 rawV[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int phys = s.vPhys[cur][vR0 + (q << 4)];
                rawV[q] = phys >= 0
                    ? __ldcg(reinterpret_cast<const uint4 *>(valBase + (size_t)phys * valStride + vHeadOff + vC16))
                    : make_uint4(0, 0, 0, 0);
            }
            if (hasNext) {
                StoreDecodeResolvedKey(r, nextKey, s.kPhys[next], s.vPhys[next], tid);
            }

            // 3. Wait for QK WGMMA (s.k is now free after wMax sync!).
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");

            const bool v0 = (s.kPhys[cur][row0] >= 0);
            const bool v1 = (s.kPhys[cur][row1] >= 0);
            float sr0[4] = {
                v0 ? fmaf(scLo[0], qkLo[0], scHi[0] * qkHi[0]) : -INFINITY,
                v0 ? fmaf(scLo[1], qkLo[1], scHi[1] * qkHi[1]) : -INFINITY,
                v0 ? fmaf(scLo[4], qkLo[2], scHi[4] * qkHi[2]) : -INFINITY,
                v0 ? fmaf(scLo[5], qkLo[3], scHi[5] * qkHi[3]) : -INFINITY
            };
            float sr1[4] = {
                v1 ? fmaf(scLo[2], qkLo[0], scHi[2] * qkHi[0]) : -INFINITY,
                v1 ? fmaf(scLo[3], qkLo[1], scHi[3] * qkHi[1]) : -INFINITY,
                v1 ? fmaf(scLo[6], qkLo[2], scHi[6] * qkHi[2]) : -INFINITY,
                v1 ? fmaf(scLo[7], qkLo[3], scHi[7] * qkHi[3]) : -INFINITY
            };

            float wMax[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float mx = fmaxf(sr0[j], sr1[j]);
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
                wMax[j] = mx;
            }
            if (lane < 4) {
                s.warpMax[hIdx[0]][warp] = wMax[0];
                s.warpMax[hIdx[1]][warp] = wMax[1];
                s.warpMax[hIdx[2]][warp] = wMax[2];
                s.warpMax[hIdx[3]][warp] = wMax[3];
            }
            __syncthreads();

            // 4. Immediately issue next tile K cp.async.cg into s.k (overlapped with softmax + V convert + PV!).
            if (hasNext) {
                LoadKTileFp8CpAsync(s.k0, s.k1, keyBase, s.kPhys[next], r.keyStride, kh, tid);
            }

            float headMax = -INFINITY;
            if (lane < kHeads) {
                const float4 vm = *reinterpret_cast<const float4 *>(s.warpMax[lane]);
                headMax = fmaxf(fmaxf(vm.x, vm.y), fmaxf(vm.z, vm.w));
            }
            float alpha[4];
            float wSum[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int hj = hIdx[j];
                const float tm = __shfl_sync(0xffffffffu, headMax, hj);
                const float mOld = mHead[j];
                const float mNew = fmaxf(mOld, tm);
                const float mSafe = (mNew == -INFINITY) ? 0.0f : mNew;
                alpha[j] = exp2f(mOld - mSafe);
                mHead[j] = mNew;
                const float p0 = exp2f(sr0[j] - mSafe);
                const float p1 = exp2f(sr1[j] - mSafe);
                const bool oddRow = (lane & 4) != 0;
                const float p0Other = __shfl_xor_sync(0xffffffffu, p0, 4);
                const float p1Other = __shfl_xor_sync(0xffffffffu, p1, 4);
                const float a = oddRow ? p1Other : p0;
                const float b = oddRow ? p1 : p0Other;
                const int storeRow = oddRow ? (row1 - 1) : row0;
                *reinterpret_cast<__half2 *>(s.p + Offset16(hj, storeRow)) = __floats2half2_rn(a, b);
                float sm = p0 + p1;
                sm += __shfl_xor_sync(0xffffffffu, sm, 4);
                sm += __shfl_xor_sync(0xffffffffu, sm, 8);
                sm += __shfl_xor_sync(0xffffffffu, sm, 16);
                wSum[j] = sm;
            }
            if (lane < 4) {
                s.warpSum[hIdx[0]][warp] = wSum[0];
                s.warpSum[hIdx[1]][warp] = wSum[1];
                s.warpSum[hIdx[2]][warp] = wSum[2];
                s.warpSum[hIdx[3]][warp] = wSum[3];
            }
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                o[half][0] *= alpha[0]; o[half][2] *= alpha[0];
                o[half][1] *= alpha[1]; o[half][3] *= alpha[1];
                o[half][4] *= alpha[2]; o[half][6] *= alpha[2];
                o[half][5] *= alpha[3]; o[half][7] *= alpha[3];
            }

            // 5. Convert already-arrived V[tile] registers -> swizzled FP16 SMEM before single sync.
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int vr = vR0 + (q << 4);
                const uint4 lo = ConvertFp8x8ToFp16(make_uint2(rawV[q].x, rawV[q].y));
                const uint4 hi = ConvertFp8x8ToFp16(make_uint2(rawV[q].z, rawV[q].w));
                *reinterpret_cast<uint4 *>(s.v + Offset64(vr, vC16 + (vOddSlab ? 8 : 0))) = vOddSlab ? hi : lo;
                *reinterpret_cast<uint4 *>(s.v + Offset64(vr, vC16 + (vOddSlab ? 0 : 8))) = vOddSlab ? lo : hi;
            }
            __syncthreads();

            float headSum = 0.0f;
            if (lane < kHeads) {
                const float4 vs = *reinterpret_cast<const float4 *>(s.warpSum[lane]);
                headSum = (vs.x + vs.y) + (vs.z + vs.w);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float tileSum = __shfl_sync(0xffffffffu, headSum, hIdx[j]);
                lHead[j] = lHead[j] * alpha[j] + tileSum;
            }

            // 6. Issue PV WGMMA: O^T[128][16] += V^T[128][64] * P^T[64][16].
            asm volatile("fence.proxy.async.shared::cta; wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
            for (int k = 0; k < kTile; k += 16) {
                const unsigned long long bp = DescK(s.p + k);
                Wgmma16_TN<true>(o[0], DescMN(s.v + k * 64), bp);
                Wgmma16_TN<true>(o[1], DescMN(s.v + 4096 + k * 64), bp);
            }
            asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
            asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
            if (hasNext) asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
            cur = next;
        }
    }

    if constexpr (!Split) {
        const float inv[4] = {
            lHead[0] > 0.0f ? 1.0f / lHead[0] : 0.0f,
            lHead[1] > 0.0f ? 1.0f / lHead[1] : 0.0f,
            lHead[2] > 0.0f ? 1.0f / lHead[2] : 0.0f,
            lHead[3] > 0.0f ? 1.0f / lHead[3] : 0.0f,
        };
        BF *outBase = output + ((size_t)row * heads + h0) * kValDim;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int d0 = half * 64 + row0;
            const int d1 = half * 64 + row1;
            outBase[hIdx[0] * kValDim + d0] = __float2bfloat16_rn(o[half][0] * inv[0]);
            outBase[hIdx[1] * kValDim + d0] = __float2bfloat16_rn(o[half][1] * inv[1]);
            outBase[hIdx[0] * kValDim + d1] = __float2bfloat16_rn(o[half][2] * inv[0]);
            outBase[hIdx[1] * kValDim + d1] = __float2bfloat16_rn(o[half][3] * inv[1]);
            outBase[hIdx[2] * kValDim + d0] = __float2bfloat16_rn(o[half][4] * inv[2]);
            outBase[hIdx[3] * kValDim + d0] = __float2bfloat16_rn(o[half][5] * inv[3]);
            outBase[hIdx[2] * kValDim + d1] = __float2bfloat16_rn(o[half][6] * inv[2]);
            outBase[hIdx[3] * kValDim + d1] = __float2bfloat16_rn(o[half][7] * inv[3]);
        }
    } else {
        auto pHead = [&](int hj) {
            return partial + (((size_t)row * heads + h0 + hj) * splits + split) * 130;
        };
        float *p0 = pHead(hIdx[0]), *p1 = pHead(hIdx[1]), *p2 = pHead(hIdx[2]), *p3 = pHead(hIdx[3]);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int d0 = half * 64 + row0;
            const int d1 = half * 64 + row1;
            p0[d0] = o[half][0]; p1[d0] = o[half][1];
            p0[d1] = o[half][2]; p1[d1] = o[half][3];
            p2[d0] = o[half][4]; p3[d0] = o[half][5];
            p2[d1] = o[half][6]; p3[d1] = o[half][7];
        }
        if (warp == 0 && lane < 4) {
            p0[128] = mHead[0]; p0[129] = lHead[0];
            p1[128] = mHead[1]; p1[129] = lHead[1];
            p2[128] = mHead[2]; p2[129] = lHead[2];
            p3[128] = mHead[3]; p3[129] = lHead[3];
        }
    }
#endif
}

__global__ __launch_bounds__(128) void FlashDecodeReduceKernel(
        const float *__restrict__ partial, BF *__restrict__ output,
        int heads, int splits) {
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const float *base = partial + ((size_t)row * heads + h) * splits * 130;
    float mMax = -INFINITY;
    float ms[16], ls[16];
    for (int s = 0; s < splits; ++s) {
        ms[s] = base[s * 130 + 128];
        ls[s] = base[s * 130 + 129];
        if (ls[s] > 0.0f) mMax = fmaxf(mMax, ms[s]);
    }
    float totalL = 0.0f;
    float acc = 0.0f;
    if (mMax > -INFINITY) {
        for (int s = 0; s < splits; ++s) {
            if (ls[s] > 0.0f) {
                const float w = exp2f(ms[s] - mMax);
                totalL += ls[s] * w;
                acc = fmaf(base[s * 130 + d], w, acc);
            }
        }
    }
    output[((size_t)row * heads + h) * 128 + d] =
        __float2bfloat16_rn(totalL > 0.0f ? acc / totalL : 0.0f);
}

inline bool PrepareDecodeKernels() {
    static thread_local std::unordered_set<int> ready;
    const int dev = FastllmCudaGetDevice();
    if (ready.count(dev)) return true;
    if (FastllmCudaGraphIsCapturingFast()) return false;
    if (cudaFuncSetAttribute(FlashDecodeFp8Kernel<false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(SmemDecodeExactFp8)) != cudaSuccess ||
        cudaFuncSetAttribute(FlashDecodeFp8Kernel<true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(SmemDecodeExactFp8)) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    ready.insert(dev);
    return true;
}

} // namespace detail

inline bool PrepareFlashDecode() {
    if (FastllmCudaRuntimeArch() != 90) return false;
    return detail::PrepareDecodeKernels();
}

inline int FlashDecodeSplits(int numRows, int heads) {
    const int groups = heads / detail::kHeads;
    if (numRows * groups >= 156) return 1;
    int splits = 1;
    while (splits < 16 && numRows * groups * splits < 234) splits *= 2;
    return splits;
}

inline bool LaunchFlashDecodeFp8(const BF *query, const float *sink,
                                 const FastllmNaiveDSARow *rows, int numRows,
                                 int heads, int kvHeads, BF *output,
                                 float *splitScratch, int splits) {
    if (numRows <= 0 || heads <= 0 || kvHeads <= 0 || (heads / kvHeads) % detail::kHeads != 0 ||
        FastllmCudaRuntimeArch() != 90) return false;
    if (splits > 1 && (!splitScratch || splits > 16)) return false;
    if (!detail::PrepareDecodeKernels()) return false;
    constexpr size_t smem = sizeof(detail::SmemDecodeExactFp8);
    const int headGroups = heads / detail::kHeads;
    for (int first = 0; first < numRows; first += kDecodeBatchLimit) {
        const int count = std::min(kDecodeBatchLimit, numRows - first);
        DecodeBatch batch{};
        std::copy_n(rows + first, count, batch.rows);
        const BF *qPtr = query + (size_t)first * heads * detail::kQkDim;
        BF *oPtr = output + (size_t)first * heads * detail::kValDim;
        if (splits <= 1) {
            detail::FlashDecodeFp8Kernel<false><<<dim3(headGroups, count), detail::kThreads, smem, cudaStreamPerThread>>>(
                qPtr, batch, sink, oPtr, nullptr, heads, kvHeads, 1);
        } else {
            detail::FlashDecodeFp8Kernel<true><<<dim3(headGroups, count, splits), detail::kThreads, smem, cudaStreamPerThread>>>(
                qPtr, batch, sink, oPtr, splitScratch, heads, kvHeads, splits);
            detail::FlashDecodeReduceKernel<<<dim3(count, heads), 128, 0, cudaStreamPerThread>>>(
                splitScratch, oPtr, heads, splits);
        }
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    return true;
}

} // namespace naive_dsa_sm90
