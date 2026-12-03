#pragma once
// Hopper SM90a fused online-softmax Flash-DSA prefill attention.
// Sixteen query heads reuse each gathered K/V tile via full-rate m64n16k16
// WGMMA with overlapped K/V global gathers, eliminating materialized score
// buffers and separate softmax/PV launches.
// For FP8 E4M3 KV caches, uses single-instruction FP8->FP16 conversion with
// per-head Q normalization and m64n16k16.f32.f16.f16 WGMMA (4x fewer
// conversion instructions and higher mantissa precision than BF16).
#include "devices/cuda/naive-n05-kv.cuh"
#include "devices/cuda/fastllm-cuda.cuh"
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

} // namespace naive_dsa_sm90
