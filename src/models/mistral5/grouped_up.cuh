#pragma once

#include "jobs.cuh"

namespace fastllm::mistral5 {

// Every expert needs a histogram entry even with fewer routes. A full
// batch has more routes than experts, including repeated visits.
constexpr int upThreads(int routes) {
    return routes <= Experts ? Experts : (routes + 31) / 32 * 32;
}

// One thread per route. Keep all visits to an expert adjacent for W2,
// and split that same permutation into groups of at most four for W1.
__global__ void UpJobs(Work w, int routes, int stride) {
    static_assert(MaxVerifyRows * Selected <= 1024 && Experts <= 1024);
    __shared__ int sizes[Experts], starts[Experts], total;
    int i = threadIdx.x;
    if (i < Experts) sizes[i] = 0;
    if (!i) total = 0;
    __syncthreads();
    int slot = i < routes ? w.routes[i] : 0;
    int rank = i < routes ? atomicAdd(sizes + slot, 1) : -1;
    __syncthreads();
    // Reserve the route range (high half) and job range (low half) together.
    if (rank == 0) starts[slot] = atomicAdd(&total, (sizes[slot] << 16) + (sizes[slot] + 3) / 4);
    __syncthreads();
    if (!i) *w.numJobs = total & 0xffff;
    if (rank < 0) return;
    int row = (starts[slot] >> 16) + rank;
    w.order[row] = i;
    if (!(rank % 4)) {
        int job = (starts[slot] & 0xffff) + rank / 4;
        w.jobs[job] = {slot * stride, min(4, sizes[slot] - rank), row};
    }
}

// Reuse each input across four adjacent outputs on wide batches and
// two on smaller batches. Each half-warp lane takes the
// two consecutive eight-value chunks previously assigned to two lanes
// of expertRows. They have the same scale, but separate FP32 partials.
template<int Rows, int Interleave>
__device__ __forceinline__ void upPair(Work w, const Expert &rec, Job job) {
    static_assert(Rows >= 1 && Rows <= 4);
    static_assert(Latent % 256 == 0);
    constexpr int Columns = Interleave > 1 ? 4 : 2;
    int row = (blockIdx.x / Interleave * blockDim.x + threadIdx.x) / 16 * Columns;
    int lane = threadIdx.x % 16;
    const BF *input[Rows];
    constexpr int Results = Columns * Rows;
    float sums[Results][2] = {};
    #pragma unroll
    for (int t = 0; t < Rows; ++t) {
        int id = w.order[job.first + (t < job.count ? t : 0)];
        input[t] = w.latent + id / Selected * Latent;
    }
    // One or two routes leave enough registers to pipeline all three K tiles.
    #pragma unroll (Interleave > 1 && Rows > 2 ? 1 : 3)
    for (int k = 16 * lane; k < Latent; k += 256) {
        uint2 weights[Columns];
        float scales[Columns];
        #pragma unroll
        for (int r = 0; r < Columns; ++r) {
            int offset = (row + r) * Latent + k;
            weights[r] = __ldcs(reinterpret_cast<const uint2 *>(rec.w1 + offset / 2));
            scales[r] = __uint_as_float(unsigned(rec.s1[offset / 32]) << 23);
        }
        #pragma unroll
        for (int z = 0; z < 2; ++z) {
            Vec8 x[Rows];
            float part[Results] = {};
            #pragma unroll
            for (int t = 0; t < Rows; ++t)
                x[t] = *reinterpret_cast<const Vec8 *>(input[t] + k + 8 * z);
            uint4 values[Columns];
            #pragma unroll
            for (int r = 0; r < Columns; ++r) values[r] = unpack8(z ? weights[r].y : weights[r].x, 127);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int r = 0; r < Columns; ++r) {
                    float2 v = bfPair(reinterpret_cast<const unsigned *>(&values[r])[j]);
                    #pragma unroll
                    for (int t = 0; t < Rows; ++t) {
                        float &p = part[Columns * t + r];
                        if constexpr (Interleave > 1) {
                            float2 a = bfPair(reinterpret_cast<const unsigned *>(&x[t])[j]);
                            p = fmaf(a.x, v.x, p);
                            p = fmaf(a.y, v.y, p);
                        } else {
                            p = fmaf(float(x[t].a[2 * j]), v.x, p);
                            p = fmaf(float(x[t].a[2 * j + 1]), v.y, p);
                        }
                    }
                }
            }
            #pragma unroll
            for (int i = 0; i < Results; ++i)
                sums[i][z] = fmaf(part[i], scales[i % Columns], sums[i][z]);
        }
    }

    // Distances 8, 4, 2, 1 here reproduce 16, 8, 4, 2 in warpSum.
    // As soon as the remaining lanes can own distinct results, exchange
    // only the discarded half of the tile. Add the original neighbors last.
    #pragma unroll
    for (int d = 8; d; d >>= 1) {
        #pragma unroll
        for (int i = 0; i < (d >= Results ? Results : d); ++i) {
            #pragma unroll
            for (int z = 0; z < 2; ++z) {
                float a = sums[i][z];
                if (d >= Results) sums[i][z] = a + __shfl_xor_sync(-1u, a, d);
                else {
                    // The three-route specialization has twelve outputs.
                    // Only four upper results exist at distance eight.
                    float b = i + d < Results ? sums[i + d][z] : 0.f;
                    float other = __shfl_xor_sync(-1u, lane & d ? a : b, d);
                    sums[i][z] = (lane & d ? b : a) + other;
                }
            }
        }
    }
    if (lane < Columns * job.count) {
        int id = w.order[job.first + lane / Columns];
        w.expertUp[id * ExpertDim + row + lane % Columns] = clampRelu2(sums[0][0] + sums[0][1]);
    }
}

// Interleave adjacent jobs at the same output rows. Repeated visits to
// the same expert can then reuse W1 cache lines across groups of four.
template<int Interleave = 1>
__global__ __launch_bounds__(128, Interleave > 1 ? 4 : 7) void GroupedUp(Work w, const Expert *records) {
    int count = *w.numJobs;
    int first = blockIdx.y * Interleave + blockIdx.x % Interleave;
    for (int i = first; i < count; i += gridDim.y * Interleave) {
        const auto &job = w.jobs[i];
        const auto &rec = records[job.expert];
        if (job.count == 1) upPair<1, Interleave>(w, rec, job);
        else if (job.count == 2) upPair<2, Interleave>(w, rec, job);
        else if (Interleave > 1 && job.count == 3) upPair<3, Interleave>(w, rec, job);
        else upPair<4, Interleave>(w, rec, job);
    }
}

} // namespace fastllm::mistral5
