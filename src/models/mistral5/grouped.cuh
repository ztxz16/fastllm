#pragma once
#include "experts.cuh"

namespace fastllm::mistral5 {

// W1 and W2 share the same route tiles. Tails have no padding reads.
constexpr int TensorGroup = 32;
struct Job {
    // Offset into the route permutation, valid on both TP ranks.
    int expert, count, first;
};

// The first row of each expert can start a job. Every additional job
// requires another full group of rows for that expert.
constexpr int maxJobs(int rows) {
    return rows <= Experts ? rows : Experts + (rows - Experts) / TensorGroup;
}

__device__ inline void appendJobs(Job *jobs, int *total, int expert, int first, int count) {
    int j = atomicAdd(total, (count + TensorGroup - 1) / TensorGroup);
    for (int i = 0; i < count; i += TensorGroup)
        jobs[j++] = {expert, min(TensorGroup, count - i), first + i};
}

// Keep each expert's tokens contiguous in both projections. Consume hits
// before admitting misses, so an early tile cannot evict a later tile's hits.
// All writes still use the original token and rank, including split batches.
__global__ void SortRoutes(Work w, int n, const int *keyToSlot) {
    __shared__ int offsets[Experts], hits, misses, total;
    int e = threadIdx.x;
    offsets[e] = 0;
    if (!e) hits = misses = total = 0;
    __syncthreads();
    for (int i = e; i < n; i += Experts) atomicAdd(offsets + w.routes[i], 1);
    __syncthreads();
    bool hit = !keyToSlot || keyToSlot[e] >= 0;
    int count = offsets[e];
    int at = count ? atomicAdd(hit ? &hits : &misses, count) : 0;
    __syncthreads();
    offsets[e] = at + (hit ? 0 : hits);
    if (!keyToSlot && count) appendJobs(w.jobs, &total, e, offsets[e], count);
    __syncthreads();
    if (!keyToSlot && !e) *w.numJobs = total;
    for (int i = e; i < n; i += Experts) {
        int id = w.routes[i];
        int j = atomicAdd(offsets + id, 1);
        w.order[j] = i;
        if (keyToSlot) w.sorted[j] = id;
    }
}

// Each tile is contiguous after SortRoutes. Cache replacement is one to
// one within each protected tile, so adjacent equal IDs stay together.
__global__ void GroupRoutes(const int *routes, int n, Job *jobs, int *numJobs, int first) {
    __shared__ int total;
    if (!threadIdx.x) total = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (i && routes[i - 1] == routes[i]) continue;
        int end = i + 1;
        while (end < n && routes[end] == routes[i]) ++end;
        appendJobs(jobs, &total, routes[i], first + i, end - i);
    }
    __syncthreads();
    if (!threadIdx.x) *numJobs = total;
}

// Expand four checkpoint E2M1 values with their original E8M0 scale.
// The portable path looks up the magnitude and copies each sign bit.
__device__ inline uint2 unpack4(unsigned q, unsigned scale) {
#if CUDART_VERSION >= 13050 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH__ / 10 == 120
    // Both nibbles use the same E8M0 exponent. Convert and scale in one instruction.
    uint2 v;
    unsigned short pair = scale * 0x101u;
    asm("{ .reg .b8 x,y,z,t; "
        "mov.b32 {x,y,z,t}, %2; "
        "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %0,x,%3; "
        "cvt.rn.scaled::n2::ue8m0.bf16x2.e2m1x2 %1,y,%3; }"
        : "=r"(v.x), "=r"(v.y) : "r"(q), "h"(pair));
    return v;
#else
    scale <<= 7;
    unsigned lo = __byte_perm(0xc0800000u, 0xc0804000u, q);
    unsigned hi = __byte_perm(0x3f3f3f00u, 0x40404040u, q);
    unsigned a = __byte_perm(lo, hi, 0x5140) | ((q & 8) << 12) | ((q & 128) << 24);
    unsigned b = __byte_perm(lo, hi, 0x7362) | ((q & 2048) << 4) | ((q & 32768) << 16);
    auto mul = [=](unsigned x) {
        __nv_bfloat162 pair(__ushort_as_bfloat16(x), __ushort_as_bfloat16(x >> 16));
        __nv_bfloat162_raw v = __hmul2(pair, __bfloat162bfloat162(__ushort_as_bfloat16(scale)));
        return unsigned(v.x) | (unsigned(v.y) << 16);
    };
    return make_uint2(mul(a), mul(b));
#endif
}

// A warp reuses 32 tokens across two 16-column fragments. Each lane
// reads a complete 32-value E8M0 group once, in checkpoint order.
constexpr int Fragments = 2, TensorColumns = 4 * 16 * Fragments;
static_assert((ExpertDim / 2) % TensorColumns == 0 && (Latent / 2) % TensorColumns == 0);

template<bool Up, int TileRows, class Record>
__device__ __forceinline__ void tensorTile(Work w, const Record &rec, const Job &job, int offset) {
    const int *order = w.order + job.first;
    const auto *weights = Up ? rec.w1 : rec.w2;
    const auto *scales = Up ? rec.s1 : rec.s2;
    constexpr int D = Up ? Latent : ExpertDim, Blocks = TileRows / 8;
    int lane = threadIdx.x % 32, r = lane / 4, sub = lane % 4;
    int first = rowId() * 16 * Fragments + r;
    int slots[2 * Blocks];
    #pragma unroll
    for (int i = 0; i < 2 * Blocks; ++i) {
        int t = 8 * (i / 2) + 2 * sub + i % 2;
        slots[i] = order[t < job.count ? t : 0];
    }
    const BF *input[Blocks];
    float acc[Fragments][Blocks][4] = {};
    #pragma unroll
    for (int t = 0; t < Blocks; ++t) {
        int i = 8 * t + r;
        int slot = order[i < job.count ? i : 0];
        input[t] = Up ? w.latent + (slot / Selected) * D : w.expertUp + slot * D;
    }
    #pragma unroll 1
    for (int base = sub * 32; base < D; base += 128) {
        uint4 weightsLo[Fragments], weightsHi[Fragments];
        unsigned scalesLo[Fragments], scalesHi[Fragments];
        #pragma unroll
        for (int col = 0; col < Fragments; ++col) {
            int row = first + col * 16;
            weightsLo[col] = *reinterpret_cast<const uint4 *>(weights + (row * D + base) / 2);
            weightsHi[col] = *reinterpret_cast<const uint4 *>(weights + ((row + 8) * D + base) / 2);
            scalesLo[col] = unsigned(scales[(row * D + base) / 32]);
            scalesHi[col] = unsigned(scales[((row + 8) * D + base) / 32]);
        }
        #pragma unroll
        for (int part = 0; part < 4; ++part) {
            int k = base + part * 8;
            uint4 x[Blocks];
            #pragma unroll
            for (int t = 0; t < Blocks; ++t) x[t] = *reinterpret_cast<const uint4 *>(input[t] + k);
            #pragma unroll
            for (int col = 0; col < Fragments; ++col) {
                unsigned lo = reinterpret_cast<const unsigned *>(&weightsLo[col])[part];
                unsigned hi = reinterpret_cast<const unsigned *>(&weightsHi[col])[part];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint2 a = unpack4(lo >> (j * 16), scalesLo[col]);
                    uint2 b = unpack4(hi >> (j * 16), scalesHi[col]);
                    #pragma unroll
                    for (int t = 0; t < Blocks; ++t)
                        mma16x8(acc[col][t], a, b, j ? x[t].z : x[t].x, j ? x[t].w : x[t].y);
                }
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < Fragments; ++c) {
        #pragma unroll
        for (int i = 0; i < 4 * Blocks; ++i) {
            int t = (i / 4) * 8 + 2 * sub + i % 2;
            if (t >= job.count) continue;
            int dst = slots[2 * (i / 4) + i % 2];
            int col = offset + first + 16 * c + ((i / 2) % 2) * 8;
            float val = acc[c][i / 4][i % 4];
            if (Up) w.expertUp[dst * ExpertDim + col] = clampRelu2(val);
            else w.expertDown[dst * Latent + col] = BF(val);
        }
    }
}

template<bool Up, class Record>
__device__ __forceinline__ void groupedTile(Work w, const Record &rec, const Job &job, int offset = 0) {
#if __CUDA_ARCH__ >= 800
    if (job.count <= 16) tensorTile<Up, 16>(w, rec, job, offset);
    else tensorTile<Up, TensorGroup>(w, rec, job, offset);
#endif
}

template<bool Up>
__global__ void TensorExpert(Work w, Layer l) {
    if (blockIdx.y >= *w.numJobs) return;
    const auto &job = w.jobs[blockIdx.y];
    groupedTile<Up>(w, l.expert(job.expert), job);
}

} // namespace fastllm::mistral5
