// Resident SM70 NVFP4 experts. Both projections read the checkpoint's single
// device allocation in TurboMind layout, including during decode graph replay.
#pragma once

#ifdef FASTLLM_ENABLE_NVFP4_TMA_MOE_SM120
#include "fastllm-nvfp4-s884-prefill.h"
#endif
#include "../linear/fastllm-nvfp4-gate-sm70.cuh"
#include "devices/cuda/qwen4-sm120-mma.cuh"

namespace fastllm {
namespace {

// The packed tile stores the expert id in 8 bits and its route offset in 12.
constexpr int kS884MaxCompactRoutes = 1 << 12;
template<bool WriteTokenIdx>
__device__ __forceinline__ void Sort256Routes(const int *ids, int *offsets,
                                              int *positions, int *order, int routes, int top, int *tiles = nullptr) {
    __shared__ int sCount[256];
    __shared__ int sOff[256];
    __shared__ int warpTotals[8];
    const int tid = threadIdx.x;
    sCount[tid] = 0;
    __syncthreads();

    // The first route per thread stays in registers. Only block zero sorts;
    // extra ranks are bounded by the 4096-route launch limit.
    extern __shared__ unsigned short extraRanks[];
    for (int i = 256 + tid; i < routes; i += 256) {
        const int e = ids[i];
        if ((unsigned)e < 256u) extraRanks[i - 256] = atomicAdd(&sCount[e], 1);
    }
    int myExp = -1;
    int myRank = 0;
    if (tid < routes) {
        myExp = ids[tid];
        if ((unsigned)myExp < 256u) {
            myRank = atomicAdd(&sCount[myExp], 1);
        }
    }
    __syncthreads();

    const int cnt = sCount[tid];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    // Under the 4096-route bound, both exclusive prefixes fit in one int.
    // Reuse the route scan to compact 16-token expert tiles in weight order.
    const int blocks = tiles ? (cnt + 15) / 16 : 0;
    const int both = cnt | (blocks << 16);
    int sum = both;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, sum, d);
        if (lane >= d) sum += v;
    }
    if (lane == 31) warpTotals[warp] = sum;
    __syncthreads();
    if (warp == 0 && lane < 8) {
        int wt = warpTotals[lane];
#pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const int v = __shfl_up_sync(0xffu, wt, d);
            if (lane >= d) wt += v;
        }
        warpTotals[lane] = wt;
    }
    __syncthreads();
    const int prefix = (warp > 0 ? warpTotals[warp - 1] : 0) + sum - both;
    const int base = prefix & 65535;
    if (tiles) {
        if (tid == 255) tiles[0] = (prefix >> 16) + blocks;
        for (int b = 0; b < blocks; ++b) {
            const int start = base + b * 16;
            tiles[1 + (prefix >> 16) + b] = tid | (start << 8) | (min(cnt - b * 16, 16) << 20);
        }
    }
    sOff[tid] = base;
    offsets[tid] = base;
    if (tid == 255) offsets[256] = base + cnt;
    __syncthreads();

    for (int i = 256 + tid; i < routes; i += 256) {
        const int e = ids[i];
        if ((unsigned)e < 256u) {
            const int pos = sOff[e] + extraRanks[i - 256];
            positions[i] = pos;
            order[pos] = WriteTokenIdx ? (i / top) : i;
        }
    }
    if (tid < routes && (unsigned)myExp < 256u) {
        const int pos = sOff[myExp] + myRank;
        positions[tid] = pos;
        order[pos] = WriteTokenIdx ? (tid / top) : tid;
    }
}

template<bool WriteTokenIdx>
__global__ __launch_bounds__(256)
void FusedRouteSort256Kernel(const int *ids, int *offsets, int *positions, int *order, int routes, int top) {
    Sort256Routes<WriteTokenIdx>(ids, offsets, positions, order, routes, top);
}

// The grouped gate needs the route permutation and the FP16 input. Both
// can be prepared independently before its graph node.
__global__ __launch_bounds__(256)
void SortRoutesAndConvertInput(const int *ids, int *offsets, int *positions, int *order, int routes, int top,
                               const float4 * __restrict__ src, uint2 * __restrict__ dst, int vecCount, int *tiles) {
    if (blockIdx.x == 0) {
        Sort256Routes<true>(ids, offsets, positions, order, routes, top, tiles);
        return;
    }
    const int i = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
    if (i < vecCount) {
        const float4 f = src[i];
        const half2 lo = __float22half2_rn(make_float2(f.x, f.y));
        const half2 hi = __float22half2_rn(make_float2(f.z, f.w));
        uint2 u;
        u.x = *reinterpret_cast<const unsigned int *>(&lo);
        u.y = *reinterpret_cast<const unsigned int *>(&hi);
        dst[i] = u;
    }
}

__global__ void SortRoutesToTokenKernel(const int * __restrict__ ids, const int * __restrict__ offsets,
                                        int * __restrict__ positions, int * __restrict__ tokenOrder,
                                        int top, int routes) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= routes) return;
    const int pos = offsets[ids[r]] + positions[r];
    positions[r] = pos;
    tokenOrder[pos] = r / top;
}

// MergeMOE stores the routed branch in FP16 before AddTo. The shared
// branch follows ToFloat16 (toward zero), then AddTo rounds the FP16 sum.
__device__ __forceinline__ float AddS884HalfBranches(float routed, float shared) {
    return __half2float(__hadd(__float2half_rn(routed), __float2half_rz(shared)));
}

enum class S884SharedAdd { None, GatedHalf, Half, Float };

template<typename T, S884SharedAdd SharedMode>
__global__ __launch_bounds__(64)
void ReduceS884RoutesVec8(const half * __restrict__ products, const float * __restrict__ scores,
                          const int * __restrict__ positions, T * __restrict__ output, int top, int hidden,
                          const half * __restrict__ sharedDown = nullptr,
                          const half * __restrict__ sharedGate = nullptr,
                          const float * __restrict__ sharedFloat = nullptr) {
    __shared__ int sPos[32];
    __shared__ float sScore[32];
    __shared__ float sSharedProb;
    const int row = blockIdx.y;
    const int base = row * top;
    if (threadIdx.x < top) {
        const int route = base + threadIdx.x;
        sPos[threadIdx.x] = positions ? positions[route] : route;
        sScore[threadIdx.x] = scores[route];
    }
    if constexpr (SharedMode == S884SharedAdd::GatedHalf) {
        if (threadIdx.x == 0) {
            sSharedProb = float(1.0 / (1.0 + double(expf(-__half2float(sharedGate[row])))));
        }
    }
    __syncthreads();
    const int h8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (h8 * 8 >= hidden) return;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    float s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
    const size_t stride8 = size_t(hidden >> 3);
    const uint4 *prod8 = reinterpret_cast<const uint4 *>(products) + h8;
    for (int j = 0; j < top; ++j) {
        const float w = sScore[j];
        const uint4 raw = __ldg(prod8 + size_t(sPos[j]) * stride8);
        const half2 *h2 = reinterpret_cast<const half2 *>(&raw);
        const float2 f0 = __half22float2(h2[0]);
        const float2 f1 = __half22float2(h2[1]);
        const float2 f2 = __half22float2(h2[2]);
        const float2 f3 = __half22float2(h2[3]);
        s0 = fmaf(w, f0.x, s0); s1 = fmaf(w, f0.y, s1);
        s2 = fmaf(w, f1.x, s2); s3 = fmaf(w, f1.y, s3);
        s4 = fmaf(w, f2.x, s4); s5 = fmaf(w, f2.y, s5);
        s6 = fmaf(w, f3.x, s6); s7 = fmaf(w, f3.y, s7);
    }
    const size_t outOff = size_t(row) * hidden + size_t(h8) * 8;
    if constexpr (SharedMode == S884SharedAdd::GatedHalf) {
        const float prob = sSharedProb;
        const uint4 sraw = __ldg(reinterpret_cast<const uint4 *>(sharedDown + outOff));
        const half2 *sh2 = reinterpret_cast<const half2 *>(&sraw);
        const float2 sf0 = __half22float2(sh2[0]);
        const float2 sf1 = __half22float2(sh2[1]);
        const float2 sf2 = __half22float2(sh2[2]);
        const float2 sf3 = __half22float2(sh2[3]);
        s0 = AddS884HalfBranches(s0, __fmul_rn(prob, sf0.x)); s1 = AddS884HalfBranches(s1, __fmul_rn(prob, sf0.y));
        s2 = AddS884HalfBranches(s2, __fmul_rn(prob, sf1.x)); s3 = AddS884HalfBranches(s3, __fmul_rn(prob, sf1.y));
        s4 = AddS884HalfBranches(s4, __fmul_rn(prob, sf2.x)); s5 = AddS884HalfBranches(s5, __fmul_rn(prob, sf2.y));
        s6 = AddS884HalfBranches(s6, __fmul_rn(prob, sf3.x)); s7 = AddS884HalfBranches(s7, __fmul_rn(prob, sf3.y));
    } else if constexpr (SharedMode == S884SharedAdd::Half) {
        const float4 *sf4 = reinterpret_cast<const float4 *>(sharedFloat + outOff);
        const float4 a = __ldg(sf4 + 0);
        const float4 b = __ldg(sf4 + 1);
        s0 = AddS884HalfBranches(s0, a.x); s1 = AddS884HalfBranches(s1, a.y); s2 = AddS884HalfBranches(s2, a.z); s3 = AddS884HalfBranches(s3, a.w);
        s4 = AddS884HalfBranches(s4, b.x); s5 = AddS884HalfBranches(s5, b.y); s6 = AddS884HalfBranches(s6, b.z); s7 = AddS884HalfBranches(s7, b.w);
    } else if constexpr (SharedMode == S884SharedAdd::Float) {
        const float4 *sf4 = reinterpret_cast<const float4 *>(sharedFloat + outOff);
        const float4 a = __ldg(sf4 + 0);
        const float4 b = __ldg(sf4 + 1);
        s0 += a.x; s1 += a.y; s2 += a.z; s3 += a.w;
        s4 += b.x; s5 += b.y; s6 += b.z; s7 += b.w;
    }
    if constexpr (std::is_same_v<T, half>) {
        union { half2 h2[4]; uint4 u4; } pack;
        pack.h2[0] = __float22half2_rn(make_float2(s0, s1));
        pack.h2[1] = __float22half2_rn(make_float2(s2, s3));
        pack.h2[2] = __float22half2_rn(make_float2(s4, s5));
        pack.h2[3] = __float22half2_rn(make_float2(s6, s7));
        *reinterpret_cast<uint4 *>(output + outOff) = pack.u4;
    } else if constexpr (std::is_same_v<T, float>) {
        float4 *dst4 = reinterpret_cast<float4 *>(output + outOff);
        dst4[0] = make_float4(s0, s1, s2, s3);
        dst4[1] = make_float4(s4, s5, s6, s7);
    }
}

template<typename T>
__global__ void ReduceS884Routes(const half * __restrict__ products, const float * __restrict__ scores,
                                 const int * __restrict__ positions, T * __restrict__ output, int top, int hidden) {
    const int row = blockIdx.y;
    const int h2 = (blockIdx.x * blockDim.x + threadIdx.x);
    if (h2 * 2 >= hidden) return;
    float s0 = 0.f, s1 = 0.f;
    const int base = row * top;
    for (int j = 0; j < top; ++j) {
        const int route = base + j;
        const int pos = positions ? positions[route] : route;
        const float w = scores[route];
        const half2 v = reinterpret_cast<const half2 *>(products + size_t(pos) * hidden)[h2];
        const float2 fv = __half22float2(v);
        s0 = fmaf(w, fv.x, s0);
        s1 = fmaf(w, fv.y, s1);
    }
    const size_t outOff = size_t(row) * hidden + size_t(h2) * 2;
    if constexpr (std::is_same_v<T, float>) {
        *reinterpret_cast<float2 *>(output + outOff) = make_float2(s0, s1);
    } else if constexpr (std::is_same_v<T, half>) {
        *reinterpret_cast<half2 *>(output + outOff) = __float22half2_rn(make_float2(s0, s1));
    } else {
        output[outOff] = T(s0);
        output[outOff + 1] = T(s1);
    }
}

template <int Pair>
__device__ __forceinline__ unsigned DecodePairE4M3Fast(unsigned word, half2 sc14) {
    const unsigned pair = word >> (4 * Pair);
    const unsigned bits = ((pair << 12) & 0x80008000u) | ((pair << 9) & 0x0e000e00u);
    half2 weights;
    memcpy(&weights, &bits, sizeof(weights));
    weights = __hmul2(weights, sc14);
    unsigned packed;
    memcpy(&packed, &weights, sizeof(packed));
    return packed;
}

__device__ __forceinline__ void Decode2E4M3Scale14Moe(
        uint16_t u01, half2 gPow8, half2 kPow14, half2 &sc0, half2 &sc1) {
    const uint32_t packed = ((uint32_t(u01) & 0xffu) << 7) | ((uint32_t(u01) & 0xff00u) << 15);
    half2 h;
    memcpy(&h, &packed, 4);
    h = __hmul2(__hmul2(h, gPow8), kPow14);
    sc0 = __low2half2(h);
    sc1 = __high2half2(h);
}

template <typename Input>
__device__ __forceinline__ void Load16HalfFromInput(const Input *src, uint4 &a, uint4 &b) {
    if constexpr (std::is_same_v<Input, half>) {
        const uint4 *x = reinterpret_cast<const uint4 *>(src);
        a = __ldg(x);
        b = __ldg(x + 1);
    } else {
        half2 pairs[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            pairs[i] = __floats2half2_rn(float(src[2 * i]), float(src[2 * i + 1]));
        }
        memcpy(&a, pairs, sizeof(a));
        memcpy(&b, pairs + 4, sizeof(b));
    }
}

template <bool Gate, typename Input>
__global__ __launch_bounds__(Gate ? 256 : 128)
void Sm70GateUpSwigluE4M3IndexedKernel(
        const Input * __restrict__ input, half * __restrict__ output,
        int k, int n, uint8_t *const * __restrict__ table,
        const int32_t * __restrict__ ids, int top) {
#if __CUDA_ARCH__ >= 700
    constexpr int kSplitWarps = 4;
    const int outCols = Gate ? (n / 2) : n;
    const int route = blockIdx.z;
    const uint8_t * __restrict__ basePtr = table[ids[route]];
    const int pairGroups = k / 32;
    const auto * __restrict__ words128 = reinterpret_cast<const uint4 *>(basePtr);
    const auto * __restrict__ scales16 = reinterpret_cast<const uint16_t *>(basePtr + size_t(n) * k / 2);
    const auto * __restrict__ globalPerTile = reinterpret_cast<const float *>(
        basePtr + size_t(n) * k / 2 + size_t(n) * (k / 16));
    const Input * __restrict__ xRow = input + size_t(Gate ? (route / top) : route) * k;
    half * __restrict__ yRow = output + size_t(route) * outCols;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int side = Gate ? (warp >> 2) : 0;
    const int split = warp & 3;
    const int tile = blockIdx.x + side * (outCols / 32);
#if __CUDA_ARCH__ == 1200
    float acc[8]={};
    const int seg=lane&3;
    const half2 g=__float2half2_rn(__ldg(globalPerTile+tile)*256.0f);
    for (int pg=split;pg<pairGroups;pg+=kSplitWarps) {
        uint4 x;
        const Input *src=xRow+pg*32+seg*8;
        if constexpr(std::is_same_v<Input,half>) x=__ldg(reinterpret_cast<const uint4*>(src));
        else {
            half tmp[8];
#pragma unroll
            for(int j=0;j<8;j++) tmp[j]=__float2half_rn(float(src[j]));
            memcpy(&x,tmp,sizeof(x));
        }
        q4sm120::block(acc,__ldg(words128+tile*k+pg*32+lane),
            __ldg(reinterpret_cast<const unsigned*>(scales16)+(tile*k+pg*32)/2+2*(lane>>2)+(seg>>1)),g,x);
    }
    __shared__ float partial[Gate?2:1][kSplitWarps][32];
    if (!seg) {
#pragma unroll
        for(int j=0;j<4;j++)partial[side][split][(lane>>2)+8*j]=acc[2*j];
    }
#else
    const int owner = (lane & 3) + ((lane & 16) >> 2);
    const int col = (lane & 12) * 2 + owner;
    const half2 gPow8 = __float2half2_rn(__ldg(globalPerTile + tile) * 256.0f);
    const half2 kPow14 = __float2half2_rn(16384.0f);

    const uint4 * __restrict__ wBase = words128 + size_t(tile) * pairGroups * 32 + col;
    const uint16_t * __restrict__ sBase = scales16 + size_t(tile) * pairGroups * 32 + col;

    float acc[8] = {};
    for (int pg = split; pg < pairGroups; pg += kSplitWarps) {
        const uint4 wv = __ldg(wBase + pg * 32);
        const uint16_t sv = __ldg(sBase + pg * 32);
        uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
        uint4 c = make_uint4(0, 0, 0, 0), d = make_uint4(0, 0, 0, 0);
        if (owner == 0) {
            Load16HalfFromInput<Input>(xRow + pg * 32, a, b);
            Load16HalfFromInput<Input>(xRow + pg * 32 + 16, c, d);
        }
        half2 scA, scB;
        Decode2E4M3Scale14Moe(sv, gPow8, kPow14, scA, scB);
        sm70gate::Accumulate(make_uint2(a.x, a.y), DecodePairE4M3Fast<0>(wv.x, scA), DecodePairE4M3Fast<1>(wv.x, scA), acc);
        sm70gate::Accumulate(make_uint2(a.z, a.w), DecodePairE4M3Fast<2>(wv.x, scA), DecodePairE4M3Fast<3>(wv.x, scA), acc);
        sm70gate::Accumulate(make_uint2(b.x, b.y), DecodePairE4M3Fast<0>(wv.y, scA), DecodePairE4M3Fast<1>(wv.y, scA), acc);
        sm70gate::Accumulate(make_uint2(b.z, b.w), DecodePairE4M3Fast<2>(wv.y, scA), DecodePairE4M3Fast<3>(wv.y, scA), acc);
        sm70gate::Accumulate(make_uint2(c.x, c.y), DecodePairE4M3Fast<0>(wv.z, scB), DecodePairE4M3Fast<1>(wv.z, scB), acc);
        sm70gate::Accumulate(make_uint2(c.z, c.w), DecodePairE4M3Fast<2>(wv.z, scB), DecodePairE4M3Fast<3>(wv.z, scB), acc);
        sm70gate::Accumulate(make_uint2(d.x, d.y), DecodePairE4M3Fast<0>(wv.w, scB), DecodePairE4M3Fast<1>(wv.w, scB), acc);
        sm70gate::Accumulate(make_uint2(d.z, d.w), DecodePairE4M3Fast<2>(wv.w, scB), DecodePairE4M3Fast<3>(wv.w, scB), acc);
    }

    __shared__ float partial[Gate ? 2 : 1][kSplitWarps][32];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = (lane & 1) + ((lane & 16) >> 2) + (i & 2);
        const int c = (lane & 12) * 2 + (lane & 2) + (i & 5);
        if (r == 0) partial[side][split][c] = acc[i];
    }
#endif
    __syncthreads();
    if (threadIdx.x < 32) {
        const int c = threadIdx.x;
        float gate = (partial[0][0][c] + partial[0][1][c]) + (partial[0][2][c] + partial[0][3][c]);
        if constexpr (Gate) {
            float up = (partial[1][0][c] + partial[1][1][c]) + (partial[1][2][c] + partial[1][3][c]);
            gate = float(__float2half_rn(gate));
            up = float(__float2half_rn(up));
            gate = (gate / (1.f + __expf(-gate))) * up;
        }
        yRow[blockIdx.x * 32 + c] = __float2half_rn(gate);
    }
#endif
}

template <bool Gate, int MaxRows, bool Compact = false>
__global__ __launch_bounds__(Gate ? 256 : 128)
void Sm70GroupedE4M3Kernel(
        const half * __restrict__ input, half * __restrict__ output,
        int k, int n, uint8_t *const * __restrict__ table,
        const int * __restrict__ offsets, const int * __restrict__ inputIdxs) {
#if __CUDA_ARCH__ >= 700
    constexpr int kSplitWarps = 4;
    // A non-native device image always implements one eight-row tile.
    constexpr int RowsPerBlock = __CUDA_ARCH__ == 1200 ? MaxRows : 8;
    int expert, start, end;
    if constexpr (Compact) {
        if (blockIdx.z >= offsets[0]) return;
        const int work = offsets[1 + blockIdx.z];
        expert = work & 255;
        start = (work >> 8) & (kS884MaxCompactRoutes - 1);
        end = start + (work >> 20);
    } else {
        expert = blockIdx.z;
        start = offsets[expert] + int(blockIdx.y) * RowsPerBlock;
        end = offsets[expert + 1];
        if (start >= end) return;
    }

    const int outCols = Gate ? (n / 2) : n;
    const int pairGroups = k / 32;
    const uint8_t * __restrict__ basePtr = table[expert];
    const auto * __restrict__ words128 = reinterpret_cast<const uint4 *>(basePtr);
    const auto * __restrict__ scales16 = reinterpret_cast<const uint16_t *>(basePtr + size_t(n) * k / 2);
    const auto * __restrict__ globalPerTile = reinterpret_cast<const float *>(
        basePtr + size_t(n) * k / 2 + size_t(n) * (k / 16));

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int side = Gate ? (warp >> 2) : 0;
    const int split = warp & 3;
    const int tile = blockIdx.x + side * (outCols / 32);
    const half2 gPow8 = __float2half2_rn(__ldg(globalPerTile + tile) * 256.0f);
#if __CUDA_ARCH__ == 1200
    // Quad lanes write pairs of rows. Four floats of padding shift each
    // pair by eight banks so that a warp fills all 32 banks in one pass.
    __shared__ float partial[Gate ? 2 : 1][kSplitWarps][RowsPerBlock][36];
#else
    const int owner = (lane & 3) + ((lane & 16) >> 2);
    const int col = (lane & 12) * 2 + owner;
    const half2 kPow14 = __float2half2_rn(16384.0f);

    const uint4 * __restrict__ wBase = words128 + size_t(tile) * pairGroups * 32 + col;
    const uint16_t * __restrict__ sBase = scales16 + size_t(tile) * pairGroups * 32 + col;

    __shared__ float partial[Gate ? 2 : 1][kSplitWarps][RowsPerBlock][32];
#endif

    for (int base = start; base < end; base += gridDim.y * RowsPerBlock) {
        const int cnt = min(end - base, RowsPerBlock);
#if __CUDA_ARCH__ == 1200
        const int token = lane >> 2;
        const half *x = token < cnt ? input + size_t(inputIdxs ? inputIdxs[base + token] : base + token) * k : nullptr;
        float acc[8] = {};
        if (RowsPerBlock == 16 && cnt > 8) {
            // Two independent M8 fragments share each packed K32 load.
            const int next = base + 8 + token;
            const half *y = next < end ? input + size_t(inputIdxs ? inputIdxs[next] : next) * k : nullptr;
            const auto *w = words128 + size_t(tile) * k + lane;
            const auto *sc = reinterpret_cast<const unsigned *>(scales16) +
                size_t(tile) * (k / 2) + (lane >> 1);
            float second[8] = {};
#pragma unroll 2
            for (int pg = split; pg < pairGroups; pg += kSplitWarps) {
                const uint4 v = __ldg(w + pg * 32);
                const unsigned sf = __ldg(sc + pg * 16);
                const int off = 4 * pg + (lane & 3);
                const uint4 lo = __ldg(reinterpret_cast<const uint4 *>(x) + off);
                const uint4 hi = y ? __ldg(reinterpret_cast<const uint4 *>(y) + off) : make_uint4(0, 0, 0, 0);
                q4sm120::block(acc, v, sf, gPow8, lo);
                q4sm120::block(second, v, sf, gPow8, hi);
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
                partial[side][split][8 + (lane & 3) * 2 + (j & 1)][token + 8 * (j >> 1)] = second[j];
        } else {
            q4sm120::expert<0, 0, kSplitWarps>(acc, basePtr, tile, x, split, k, n);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j)
            partial[side][split][(lane & 3) * 2 + (j & 1)][token + 8 * (j >> 1)] = acc[j];
#else
        const half * __restrict__ xRow =
            (owner < cnt) ? (input + size_t(inputIdxs ? inputIdxs[base + owner] : (base + owner)) * k) : nullptr;
        float acc[8] = {};
        for (int pg = split; pg < pairGroups; pg += kSplitWarps) {
            const uint4 wv = __ldg(wBase + pg * 32);
            const uint16_t sv = __ldg(sBase + pg * 32);
            uint4 a = make_uint4(0, 0, 0, 0), b = make_uint4(0, 0, 0, 0);
            uint4 c = make_uint4(0, 0, 0, 0), d = make_uint4(0, 0, 0, 0);
            if (xRow) {
                const uint4 *xp = reinterpret_cast<const uint4 *>(xRow + pg * 32);
                a = __ldg(xp + 0); b = __ldg(xp + 1);
                c = __ldg(xp + 2); d = __ldg(xp + 3);
            }
            half2 scA, scB;
            Decode2E4M3Scale14Moe(sv, gPow8, kPow14, scA, scB);
            sm70gate::Accumulate(make_uint2(a.x, a.y), DecodePairE4M3Fast<0>(wv.x, scA), DecodePairE4M3Fast<1>(wv.x, scA), acc);
            sm70gate::Accumulate(make_uint2(a.z, a.w), DecodePairE4M3Fast<2>(wv.x, scA), DecodePairE4M3Fast<3>(wv.x, scA), acc);
            sm70gate::Accumulate(make_uint2(b.x, b.y), DecodePairE4M3Fast<0>(wv.y, scA), DecodePairE4M3Fast<1>(wv.y, scA), acc);
            sm70gate::Accumulate(make_uint2(b.z, b.w), DecodePairE4M3Fast<2>(wv.y, scA), DecodePairE4M3Fast<3>(wv.y, scA), acc);
            sm70gate::Accumulate(make_uint2(c.x, c.y), DecodePairE4M3Fast<0>(wv.z, scB), DecodePairE4M3Fast<1>(wv.z, scB), acc);
            sm70gate::Accumulate(make_uint2(c.z, c.w), DecodePairE4M3Fast<2>(wv.z, scB), DecodePairE4M3Fast<3>(wv.z, scB), acc);
            sm70gate::Accumulate(make_uint2(d.x, d.y), DecodePairE4M3Fast<0>(wv.w, scB), DecodePairE4M3Fast<1>(wv.w, scB), acc);
            sm70gate::Accumulate(make_uint2(d.z, d.w), DecodePairE4M3Fast<2>(wv.w, scB), DecodePairE4M3Fast<3>(wv.w, scB), acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = (lane & 1) + ((lane & 16) >> 2) + (i & 2);
            const int c = (lane & 12) * 2 + (lane & 2) + (i & 5);
            if (r < cnt) partial[side][split][r][c] = acc[i];
        }
#endif
        __syncthreads();
        const int totalOut = cnt * 32;
        for (int idx = threadIdx.x; idx < totalOut; idx += blockDim.x) {
            const int r = idx >> 5, c = idx & 31;
            float gate = (partial[0][0][r][c] + partial[0][1][r][c]) + (partial[0][2][r][c] + partial[0][3][r][c]);
            if constexpr (Gate) {
                float up = (partial[1][0][r][c] + partial[1][1][r][c]) + (partial[1][2][r][c] + partial[1][3][r][c]);
                gate = float(__float2half_rn(gate));
                up = float(__float2half_rn(up));
                gate = (gate / (1.f + __expf(-gate))) * up;
            }
            output[size_t(base + r) * outCols + blockIdx.x * 32 + c] = __float2half_rn(gate);
        }
        if constexpr (Compact && RowsPerBlock == 16) break;
        __syncthreads();
    }
#endif
}
}

#ifdef FASTLLM_ENABLE_NVFP4_TMA_MOE_SM120
// Borrow the same resident pointer table and scratch slot as the W4A16 path.
bool cuda::nvfp4_tma_moe::TryPackedPrefill(const Data &input, const Data &ids, const Data &scores,
                                          const Data &shared, const Data *gate, Data **weights, int count,
                                          Data &output, Data &workspace) {
    if (!IsOptInW4A4Active() || count != 514 || !weights || !weights[2] ||
        weights[2]->dataType != NVFP4_BLOCK_16_S884_E4M3 || input.dims.size() != 2 ||
        input.dims[0] < MinW4A4Rows || input.dims[1] != 2048 || (input.dataType != FLOAT16 && input.dataType != FLOAT32) ||
        ids.dims != std::vector<int>{input.dims[0], 8} || scores.dims != ids.dims ||
        ids.dataType != INT32 || scores.dataType != FLOAT32 || shared.dims != input.dims ||
        shared.dataType != (gate ? FLOAT16 : FLOAT32) || input.dataDeviceIds.size() != 1 ||
        output.isFake || output.cudaDataBorrowed || workspace.isFake || workspace.cudaDataBorrowed ||
        &workspace == &output || (output.cudaData && workspace.cudaData == output.cudaData) ||
        (gate && (gate->dataType != FLOAT16 || gate->Count(0) != input.dims[0])) ||
        FastllmCudaRuntimeArch() != 120 || FastllmCudaGraphIsCapturingFast()) return false;
    for (const Data *d : {&input, &ids, &scores, &shared, gate}) {
        if (d && (d->dataDevice != CUDA || !d->cudaData || d->dataDeviceIds != input.dataDeviceIds ||
                  (uintptr_t(d->cudaData) & 15) || d->cudaData == output.cudaData ||
                  d->cudaData == workspace.cudaData)) return false;
    }
    PrefillParams p;
    p.device = FastllmCudaGetDevice();
    if (input.dataDeviceIds[0] != p.device ||
        cudaDeviceGetAttribute(&p.sms, cudaDevAttrMultiProcessorCount, p.device) != cudaSuccess) return false;
    FastllmMoeNVFP4ExpertTable *table = nullptr;
    if (!FastllmGetMoeNVFP4ExpertTable(weights, count, 2048, 512, table, true)) return false;
    if (output.expansionSize && (output.dataType != FLOAT32 || output.dataDeviceIds != input.dataDeviceIds))
        output.FreeSpace();
    output.dataDevice = CUDA;
    output.dataDeviceIds = input.dataDeviceIds;
    output.dataType = FLOAT32;
    output.Resize(input.dims);
    output.Allocate(false);
    p.weights.experts = table->experts;
    p.weights.hidden = table->hidden;
    p.weights.intermediate = table->inter;
    p.batch = input.dims[0];
    p.topk = 8;
    p.input = input.cudaData;
    p.floatInput = input.dataType == FLOAT32;
    p.indices = static_cast<const int *>(ids.cudaData);
    p.scores = static_cast<const float *>(scores.cudaData);
    p.shared = shared.cudaData;
    p.sharedGate = gate ? gate->cudaData : nullptr;
    p.output = static_cast<float *>(output.cudaData);
    p.stream = cudaStreamPerThread;
    return ExecutePackedPrefill(p, table->gateWeights, table->downWeights, workspace);
}
#endif

static bool TryRunCudaSm70PackedMoe(const Data &input, const Data &indices, const Data &scores, Data &output,
                                     Data &activation, Data &projected, Data &metadata, Data **weights, int count,
                                     DataType outputType, const Data *shared, const Data *sharedGate,
                                     int parallelJoinLayer = -1, bool sharedFloatAdd = false) {
    if (input.dims.size() != 2 || indices.dims.size() != 2 || indices.dims != scores.dims ||
        input.dims[0] != indices.dims[0] || !input.cudaData || !indices.cudaData || !scores.cudaData ||
        indices.dataType != INT32 || scores.dataType != FLOAT32 ||
        (input.dataType != FLOAT16 && input.dataType != FLOAT32 && input.dataType != BFLOAT16) ||
        !weights || count < 4 || !weights[3] || weights[3]->dims.size() != 2)
        throw std::invalid_argument("Invalid SM70 NVFP4 expert inputs");
    const int rows = input.dims[0], top = indices.dims[1], experts = count / 2 - 1;
    const int hidden = input.dims[1], inter = weights[3]->dims[1];
    if (rows <= 0 || top <= 0 || top > experts || rows > INT_MAX / top ||
        inter <= 0 || inter > INT_MAX / 2 || hidden <= 0 || inter % 32 || hidden % 32)
        throw std::invalid_argument("Invalid SM70 NVFP4 expert shape");
    const int routes = rows * top;
    FastllmMoeNVFP4ExpertTable *table = nullptr;
    if (!FastllmGetMoeNVFP4ExpertTable(weights, count, hidden, inter, table, true))
        return false;
    const auto stream = cudaStreamPerThread;
    const auto *ids = static_cast<const int *>(indices.cudaData);
    const auto *mix = static_cast<const float *>(scores.cudaData);
    auto prepare = [&](Data &data, DataType type, const std::vector<int> &shape) {
        if (data.expansionSize && (data.dataType != type || !data.cudaData)) data.FreeSpace();
        data.dataDevice = CUDA;
        data.dataDeviceIds = input.dataDeviceIds;
        data.dataType = type;
        data.Resize(shape);
        data.Allocate(false);
    };
    prepare(output, outputType, input.dims);
    const bool indexed = (rows <= 4 || (rows <= 8 && (FastllmCudaRuntimeArch() == 70 || FastllmCudaRuntimeArch() == 120) && top == 8)) && routes <= 65535;
    const bool indexedGate = !indexed && input.dataType == FLOAT16 &&
        (routes > 256 || (experts == 256 && top == 8 && rows >= 8 && hidden == 2048 && inter == 128));
    const bool indexedFloatGate = !indexed && input.dataType == FLOAT32 && experts == 256 &&
        (routes <= 256 || (routes <= kS884MaxCompactRoutes && table->weightType == NVFP4_BLOCK_16_S884_E4M3 &&
                           FastllmCudaRuntimeArch() == 120)) &&
        rows <= INT_MAX / (hidden >> 2) &&
        (reinterpret_cast<uintptr_t>(input.cudaData) & 15) == 0;
    prepare(activation, FLOAT16, {routes, (indexed || indexedGate) ? inter : std::max(hidden, inter)});
    prepare(projected, FLOAT16, {routes, indexed ? hidden : std::max(2 * inter, hidden)});
    auto *a = static_cast<half *>(activation.cudaData);
    auto *p = static_cast<half *>(projected.cudaData);
    int *positions = nullptr;
    const bool isE4M3 = (table->weightType == NVFP4_BLOCK_16_S884_E4M3);
    if (indexed) {
        const dim3 gateGrid(inter / 32, 1, routes), downGrid(hidden / 32, 1, routes);
        if (isE4M3) {
            auto gateE4M3 = [&](auto *src) {
                Sm70GateUpSwigluE4M3IndexedKernel<true><<<gateGrid, 256, 0, stream>>>(
                    src, a, hidden, 2 * inter, table->gateWeights, ids, top);
            };
            if (input.dataType == FLOAT16) gateE4M3(static_cast<const half *>(input.cudaData));
            else if (input.dataType == FLOAT32) gateE4M3(static_cast<const float *>(input.cudaData));
            else gateE4M3(static_cast<const __nv_bfloat16 *>(input.cudaData));
            Sm70GateUpSwigluE4M3IndexedKernel<false><<<downGrid, 128, 0, stream>>>(
                a, p, inter, hidden, table->downWeights, ids, top);
        } else {
            auto gate = [&](auto *src) {
                sm70gate::GateUpSwiglu<1, true, true><<<gateGrid, sm70gate::kThreads, 0, stream>>>(
                    nullptr, nullptr, src, a, hidden, 2 * inter, 1, table->gateWeights, ids, top);
            };
            if (input.dataType == FLOAT16) gate(static_cast<const half *>(input.cudaData));
            else if (input.dataType == FLOAT32) gate(static_cast<const float *>(input.cudaData));
            else gate(static_cast<const __nv_bfloat16 *>(input.cudaData));
            sm70gate::GateUpSwiglu<1, false, true><<<downGrid, sm70gate::kThreads / 2, 0, stream>>>(
                nullptr, nullptr, a, p, inter, hidden, 1, table->downWeights, ids, top);
        }
    } else {
        // Offsets, both route permutations, and two device pointer descriptors
        // per expert. The two projections reuse the same descriptor workspace.
        const size_t descriptorOffset = (size_t(experts + 1) + 2 * size_t(routes) + 3) / 4 * 4;
        const bool compact = indexedFloatGate && isE4M3 && routes > 256;
        const int maxTiles = compact ? experts + (routes - 1) / 16 : 0;
        const size_t words = descriptorOffset + (compact ? size_t(maxTiles + 1) :
            awq_sm70::ResidentNvfp4WorkspaceBytes(experts) / sizeof(int));
        if (words > INT_MAX) throw std::overflow_error("SM70 NVFP4 route metadata is too large");
        prepare(metadata, INT32, {int(words)});
        auto *offsets = static_cast<int *>(metadata.cudaData);
        positions = offsets + experts + 1;
        int *order = positions + routes;
        void *descriptors = offsets + descriptorOffset;
        if (indexedFloatGate) {
            const int vecCount = rows * (hidden >> 2);
            SortRoutesAndConvertInput<<<1 + (unsigned(vecCount) + 255) / 256, 256,
                std::max(0, routes - 256) * sizeof(unsigned short), stream>>>(
                ids, offsets, positions, order, routes, top,
                static_cast<const float4 *>(input.cudaData), reinterpret_cast<uint2 *>(a), vecCount, compact ? static_cast<int *>(descriptors) : nullptr);
        } else if (experts == 256 && routes <= 256) {
            if (indexedGate) {
                FusedRouteSort256Kernel<true><<<1, 256, 0, stream>>>(ids, offsets, positions, order, routes, top);
            } else {
                FusedRouteSort256Kernel<false><<<1, 256, 0, stream>>>(ids, offsets, positions, order, routes, top);
            }
        } else {
            legacy_experts::check(cudaMemsetAsync(offsets, 0, experts * sizeof(int), stream));
            const int blocks = (routes - 1) / 256 + 1;
            legacy_experts::rankRoutes<<<blocks, 256, 0, stream>>>(ids, offsets, positions, experts, routes);
            legacy_experts::prefixCounts<<<1, 32, 0, stream>>>(offsets, experts);
            if (indexedGate) {
                SortRoutesToTokenKernel<<<blocks, 256, 0, stream>>>(ids, offsets, positions, order, top, routes);
            } else {
                legacy_experts::sortRoutes<<<blocks, 256, 0, stream>>>(ids, offsets, positions, order, routes,
                                                                       nullptr, nullptr, positions);
            }
        }
        const half *gateInput = a;
        int *gateIdxs = nullptr;
        if (indexedGate || indexedFloatGate) {
            if (indexedGate) gateInput = static_cast<const half *>(input.cudaData);
            gateIdxs = order;
        } else {
            auto gather = [&](auto *src) {
                legacy_experts::gather<<<routes, 256, 0, stream>>>(src, a, order, top, hidden);
            };
            if (input.dataType == FLOAT16) gather(static_cast<const half *>(input.cudaData));
            else if (input.dataType == FLOAT32) gather(static_cast<const float *>(input.cudaData));
            else gather(static_cast<const __nv_bfloat16 *>(input.cudaData));
        }
        if (isE4M3) {
            // Compact tiles already encode their row range. Otherwise stripe
            // long lists over CTAs without changing the reduction along K.
            const bool stripe = !compact && FastllmCudaRuntimeArch() == 120;
            const bool paired = stripe && routes > 256;
            const int groups = stripe ? std::min(8, 1 + (rows - 1) / (paired ? 128 : 64)) : 1;
            const int tiles = compact ? maxTiles : experts;
            const int *work = compact ? static_cast<const int *>(descriptors) : offsets;
            // Reuse the input buffer only after the gate has consumed it.
            half *actDst = gateInput == a ? p : a;
            half *downDst = actDst == p ? a : p;
            auto launch = [&](auto tile, auto compactTag) {
                constexpr int width = decltype(tile)::value;
                constexpr bool packed = decltype(compactTag)::value;
                Sm70GroupedE4M3Kernel<true, width, packed><<<dim3(inter / 32, groups, tiles), 256, 0, stream>>>(
                    gateInput, actDst, hidden, 2 * inter, table->gateWeights, work, gateIdxs);
                Sm70GroupedE4M3Kernel<false, width, packed><<<dim3(hidden / 32, groups, tiles), 128, 0, stream>>>(
                    actDst, downDst, inter, hidden, table->downWeights, work, nullptr);
            };
            if (compact) launch(std::integral_constant<int, 16>{}, std::true_type{});
            else if (paired) launch(std::integral_constant<int, 16>{}, std::false_type{});
            else launch(std::integral_constant<int, 8>{}, std::false_type{});
            p = downDst;
        } else {
            const bool gateOk = table->gateOperands
                ? awq_sm70::GroupedResidentNvfp4Prepared(table->gateOperands, experts, offsets, routes, hidden, 2 * inter, gateInput, p, stream, gateIdxs)
                : awq_sm70::GroupedResidentNvfp4(table->gateWeights, experts, offsets, routes, hidden, 2 * inter, gateInput, p, descriptors, stream, gateIdxs);
            if (!gateOk)
                throw std::runtime_error("SM70 NVFP4 grouped gate/up projection failed");
            projected.Resize({routes, 2 * inter});
            activation.Resize({routes, inter});
            if (!FastllmCudaSwiglu(projected, activation))
                throw std::runtime_error("SM70 NVFP4 grouped swiglu failed");
            const bool downOk = table->downOperands
                ? awq_sm70::GroupedResidentNvfp4Prepared(table->downOperands, experts, offsets, routes, inter, hidden, a, p, stream)
                : awq_sm70::GroupedResidentNvfp4(table->downWeights, experts, offsets, routes, inter, hidden, a, p, descriptors, stream);
            if (!downOk)
                throw std::runtime_error("SM70 NVFP4 grouped down projection failed");
        }
    }
    if (parallelJoinLayer >= 0) {
        FastllmCudaGraphMarkParallelJoin(parallelJoinLayer);
    }
    auto reduce = [&](auto *dst) {
        using OutT = std::remove_pointer_t<decltype(dst)>;
        if constexpr (std::is_same_v<OutT, half> || std::is_same_v<OutT, float>) {
            if ((shared || rows > 32) && (hidden & 7) == 0 && top <= 32) {
                const dim3 reduceGrid((hidden / 8 + 63) / 64, rows);
                if (shared && sharedGate) {
                    ReduceS884RoutesVec8<OutT, S884SharedAdd::GatedHalf><<<reduceGrid, 64, 0, stream>>>(
                        p, mix, positions, dst, top, hidden,
                        static_cast<const half *>(shared->cudaData),
                        static_cast<const half *>(sharedGate->cudaData), nullptr);
                    return;
                } else if (shared && sharedFloatAdd) {
                    ReduceS884RoutesVec8<OutT, S884SharedAdd::Float><<<reduceGrid, 64, 0, stream>>>(
                        p, mix, positions, dst, top, hidden,
                        nullptr, nullptr, static_cast<const float *>(shared->cudaData));
                    return;
                } else if (shared) {
                    ReduceS884RoutesVec8<OutT, S884SharedAdd::Half><<<reduceGrid, 64, 0, stream>>>(
                        p, mix, positions, dst, top, hidden,
                        nullptr, nullptr, static_cast<const float *>(shared->cudaData));
                    return;
                }
                ReduceS884RoutesVec8<OutT, S884SharedAdd::None><<<reduceGrid, 64, 0, stream>>>(p, mix, positions, dst, top, hidden);
                return;
            }
        }
        const dim3 reduceGrid((hidden / 2 + 127) / 128, rows);
        ReduceS884Routes<<<reduceGrid, 128, 0, stream>>>(p, mix, positions, dst, top, hidden);
    };
    if (output.dataType == FLOAT16) reduce(static_cast<half *>(output.cudaData));
    else if (output.dataType == FLOAT32) reduce(static_cast<float *>(output.cudaData));
    else reduce(static_cast<__nv_bfloat16 *>(output.cudaData));
    legacy_experts::check(cudaGetLastError());
    return true;
}

void RunCudaSm70PackedMoe(const Data &input, const Data &indices, const Data &scores, Data &output,
                         Data &activation, Data &projected, Data &metadata, Data **weights, int count) {
    if (!TryRunCudaSm70PackedMoe(input, indices, scores, output, activation, projected, metadata, weights, count,
                                input.dataType, nullptr, nullptr))
        throw std::runtime_error("SM70 NVFP4 expert table is unavailable");
}
}

bool FastllmCudaTrySm70PrefillAddSharedTyped(const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, const fastllm::Data &shared, fastllm::Data &output,
        fastllm::Data &gateUp, fastllm::Data &middle, fastllm::Data **weights, int count,
        fastllm::DataType outputType, const fastllm::Data *sharedGate) {
    using namespace fastllm;
    if (input.dims.size() != 2 || index.dims.size() != 2 || index.dims != score.dims ||
        input.dims[0] != index.dims[0] || !FastllmCudaCanShareSm70PrefillInput(weights, count, index.Count(0)) ||
        input.dataType != FLOAT16 || index.dataType != INT32 || score.dataType != FLOAT32 ||
        outputType != FLOAT16 ||
        !input.cudaData || !index.cudaData || !score.cudaData || !shared.cudaData ||
        input.dataDeviceIds.size() != 1 || input.dataDeviceIds != shared.dataDeviceIds ||
        shared.dims != input.dims || (input.dims[1] & 7) != 0 || index.dims[1] > 32 ||
        output.cudaData == shared.cudaData || (reinterpret_cast<uintptr_t>(shared.cudaData) & 15) != 0) {
        return false;
    }
    if (sharedGate) {
        if (shared.dataType != FLOAT16 || sharedGate->dataType != FLOAT16 ||
            !sharedGate->cudaData || sharedGate->dataDeviceIds != input.dataDeviceIds ||
            sharedGate->Count(0) != uint64_t(input.dims[0])) return false;
    } else if (shared.dataType != FLOAT32) {
        return false;
    }
    Data metadata;
    return TryRunCudaSm70PackedMoe(input, index, score, output, gateUp, middle, metadata, weights, count,
                                  outputType, &shared, sharedGate);
}

bool FastllmCudaTrySm70DecodeAddShared(const fastllm::Data &input, const fastllm::Data &index,
        const fastllm::Data &score, const fastllm::Data &shared, fastllm::Data &output,
        fastllm::Data &gateUp, fastllm::Data &middle, fastllm::Data &metadata,
        fastllm::Data **weights, int count, int parallelJoinLayer, bool fp16Output) {
    using namespace fastllm;
    if (input.dims.size() != 2 || index.dims.size() != 2 || index.dims != score.dims ||
        input.dims[0] != index.dims[0] || input.dataType != FLOAT32 ||
        index.dataType != INT32 || score.dataType != FLOAT32 || shared.dataType != FLOAT32 ||
        !input.cudaData || !index.cudaData || !score.cudaData || !shared.cudaData ||
        input.dataDeviceIds.size() != 1 || input.dataDeviceIds != shared.dataDeviceIds ||
        input.dataDeviceIds.front() != FastllmCudaGetDevice() ||
        shared.dims != input.dims || (input.dims[1] & 31) != 0 || index.dims[1] > 32 ||
        !weights || count < 4 || weights[0] != nullptr || !weights[2] || !weights[3] ||
        (weights[2]->dataType != NVFP4_BLOCK_16_S884 && weights[2]->dataType != NVFP4_BLOCK_16_S884_E4M3) ||
        weights[3]->dims.size() != 2 ||
        weights[3]->dims[1] <= 0 || (weights[3]->dims[1] & 31) != 0 ||
        output.cudaData == shared.cudaData ||
        (reinterpret_cast<uintptr_t>(shared.cudaData) & 15) != 0) {
        return false;
    }
    return TryRunCudaSm70PackedMoe(input, index, score, output, gateUp, middle, metadata, weights, count,
                                  fp16Output ? FLOAT16 : FLOAT32, &shared, nullptr, parallelJoinLayer, true);
}

bool FastllmCudaGetSm70Nvfp4ExpertTables(fastllm::Data **weights, int count, int hidden, int inter,
                                         uint8_t **&gateWeights, uint8_t **&downWeights) {
    FastllmMoeNVFP4ExpertTable *table = nullptr;
    if (!FastllmGetMoeNVFP4ExpertTable(weights, count, hidden, inter, table, true) ||
        !table || !table->gateWeights || !table->downWeights) {
        return false;
    }
    gateWeights = table->gateWeights;
    downWeights = table->downWeights;
    return true;
}
