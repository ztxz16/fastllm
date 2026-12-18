#pragma once
#include "experts.cuh"

namespace fastllm::mistral5 {

// Keep each expert's tokens contiguous in both projections. Consume hits
// before admitting misses, so an early tile cannot evict a later tile's hits.
// All writes still use the original token and rank, including split batches.
__global__ void SortRoutes(Work w, int n, const int *keyToSlot) {
    __shared__ int offsets[Experts], hits, misses;
    int e = threadIdx.x;
    offsets[e] = 0;
    if (!e) hits = misses = 0;
    __syncthreads();
    for (int i = e; i < n; i += Experts) atomicAdd(offsets + w.routes[i], 1);
    __syncthreads();
    bool hit = !keyToSlot || keyToSlot[e] >= 0;
    int count = offsets[e];
    int at = count ? atomicAdd(hit ? &hits : &misses, count) : 0;
    __syncthreads();
    offsets[e] = at + (hit ? 0 : hits);
    __syncthreads();
    for (int i = e; i < n; i += Experts) {
        int id = w.routes[i];
        int j = atomicAdd(offsets + id, 1);
        w.order[j] = i;
        w.sorted[j] = id;
    }
}

// W1 and W2 share the same route tiles. Tails have no padding reads.
constexpr int Group = 4, TensorGroup = 8;
struct Job {
    int expert, count, slots[TensorGroup];
};

// Each tile is contiguous after SortRoutes. Cache replacement is one to
// one within each protected tile, so adjacent equal IDs stay together.
__global__ void GroupRoutes(const int *routes, int n, Job *jobs, int *numJobs, const int *order,
                            int group = Group) {
    __shared__ int total;
    if (!threadIdx.x) total = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (i && routes[i - 1] == routes[i]) continue;
        int end = i + 1;
        while (end < n && routes[end] == routes[i]) ++end;
        int j = atomicAdd(&total, (end - i + group - 1) / group);
        for (int k = i; k < end; k += group) {
            auto &job = jobs[j++];
            job.expert = routes[i];
            job.count = min(group, end - k);
            for (int t = 0; t < job.count; ++t) job.slots[t] = order[k + t];
        }
    }
    __syncthreads();
    if (!threadIdx.x) *numJobs = total;
}

template<bool Up, int Rows, class Record>
__device__ inline void strictTile(Work w, const Record &rec, const Job &job, int row, int first = 0) {
    constexpr int Inner = Up ? Latent : ExpertDim;
    const BF *input[Rows];
    float sum[Rows] = {};
    #pragma unroll
    for (int j = 0; j < Rows; ++j) {
        int slot = job.slots[j];
        input[j] = Up ? w.latent + slot / Selected * Inner : w.expertUp + slot * Inner;
    }
    expertRows<Inner>(Up ? rec.w1 : rec.w2, Up ? rec.s1 : rec.s2, input, row, sum);
    if (!(threadIdx.x & 31)) {
        #pragma unroll
        for (int j = 0; j < Rows; ++j) {
            int slot = job.slots[j];
            if (Up) w.expertUp[slot * ExpertDim + first + row] = clampRelu2(sum[j]);
            else w.expertDown[slot * Latent + first + row] = BF(sum[j]);
        }
    }
}

template<bool Up, class Record>
__device__ inline void groupedTile(Work w, const Record &rec, const Job &job, int first = 0) {
    if (job.count == 4) strictTile<Up, 4>(w, rec, job, rowId(), first);
    else if (job.count == 3) strictTile<Up, 3>(w, rec, job, rowId(), first);
    else if (job.count == 2) strictTile<Up, 2>(w, rec, job, rowId(), first);
    else strictTile<Up, 1>(w, rec, job, rowId(), first);
}

template<bool Up>
__global__ void GroupedExpert(Work w, Layer l) {
    if (blockIdx.y >= *w.numJobs) return;
    const auto &job = w.jobs[blockIdx.y];
    groupedTile<Up>(w, l.expert(job.expert), job);
}

// The SM120 EP path consumes MXFP8 and gated pairs. Nano has one W1,
// BF16 activations and ClampedReLU2. Keep the grouped schedule and read
// the original E2M1 records in-place without an activation quantizer.
__device__ inline unsigned expandPair(unsigned q, float scale) {
#if CUDART_VERSION >= 12080 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    __half2 pair = __nv_cvt_fp4x2_to_halfraw2(q, __NV_E2M1);
    float2 v = __half22float2(pair);
#else
    float2 v = make_float2(e2m1(q), e2m1(q >> 4));
#endif
    __nv_bfloat162_raw bits = __floats2bfloat162_rn(v.x * scale, v.y * scale);
    return unsigned(bits.x) | (unsigned(bits.y) << 16);
}

template<bool Up>
__global__ void TensorExpert(Work w, Layer l) {
#if __CUDA_ARCH__ >= 800
    if (blockIdx.y >= *w.numJobs) return;
    const auto &job = w.jobs[blockIdx.y];
    const auto &rec = l.expert(job.expert);
    const auto *weights = Up ? rec.w1 : rec.w2;
    const auto *scales = Up ? rec.s1 : rec.s2;
    constexpr int D = Up ? Latent : ExpertDim;
    int lane = threadIdx.x % 32, r = lane / 4, sub = lane % 4;
    int row = rowId() * 16 + r;
    int slot = job.slots[r < job.count ? r : 0];
    const BF *input = Up ? w.latent + (slot / Selected) * D : w.expertUp + slot * D;
    float acc[4] = {};
    #pragma unroll 2
    for (int k = sub * 8; k < D; k += 32) {
        // The same K permutation in A and B makes each lane's 8 values
        // contiguous. Each pair of MMAs covers one E8M0 scale group.
        uint4 x = *reinterpret_cast<const uint4 *>(input + k);
        unsigned lo = *reinterpret_cast<const unsigned *>(weights + (row * D + k) / 2);
        unsigned hi = *reinterpret_cast<const unsigned *>(weights + ((row + 8) * D + k) / 2);
        float s0 = __uint_as_float(unsigned(scales[(row * D + k) / 32]) << 23);
        float s1 = __uint_as_float(unsigned(scales[((row + 8) * D + k) / 32]) << 23);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            unsigned a = expandPair(lo >> (j * 16), s0);
            unsigned b = expandPair(hi >> (j * 16), s1);
            unsigned c = expandPair(lo >> (j * 16 + 8), s0);
            unsigned d = expandPair(hi >> (j * 16 + 8), s1);
            unsigned u = j ? x.z : x.x, v = j ? x.w : x.y;
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                : "r"(a), "r"(b), "r"(c), "r"(d), "r"(u), "r"(v));
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int t = 2 * sub + i % 2;
        if (t >= job.count) continue;
        int dst = job.slots[t], col = row + (i / 2) * 8;
        if (Up) w.expertUp[dst * ExpertDim + col] = clampRelu2(acc[i]);
        else w.expertDown[dst * Latent + col] = BF(acc[i]);
    }
#endif
}

} // namespace fastllm::mistral5
