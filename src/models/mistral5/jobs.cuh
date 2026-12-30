#pragma once
#include "experts.cuh"

namespace fastllm::mistral5 {

// W1 and W2 share the same route tiles. Tails have no padding reads.
#if FASTLLM_NANO_SM7X == 75
// Reuse a decoded MXFP4 fragment across six groups of eight routes.
constexpr int TensorGroup = 48;
#else
constexpr int TensorGroup = 32;
#endif
struct Job {
    // Offset into the route permutation, valid on both TP ranks.
    int expert, count, first;
};

// The first row of each expert can start a job. Every additional job
// requires another full group of rows for that expert.
constexpr int maxJobs(int rows, int keys = Experts) {
    return rows <= keys ? rows : keys + (rows - keys) / TensorGroup;
}

__device__ inline void appendJobs(Job *jobs, int *total, int expert, int first, int count) {
    int j = atomicAdd(total, (count + TensorGroup - 1) / TensorGroup);
    for (int i = 0; i < count; i += TensorGroup)
        jobs[j++] = {expert, min(TensorGroup, count - i), first + i};
}

#if FASTLLM_NANO_SM7X == 75
// For W2, keep a lossless representation in the routed activation buffer.
// The common path stores exact shifted halves. Keep both the original BF16
// and column for every value that cannot round-trip through this conversion.
// Overflow rows remain in the original format for direct BF16 dot products.
constexpr int FixStride = 512;
constexpr int MaxFix = FixStride / 2 - 1;
static_assert(Selected * FixStride <= DenseDim);
constexpr int LatentStride = Latent + 8;
static_assert(LatentStride <= Selected * FixStride);

void packLatent(Work w, int rows, cudaStream_t s);
#endif

void runExperts(Work w, Layer l, int jobs, cudaStream_t s, const Expert *stage, bool keepInexact, short *packed);
void runWideExperts(Work w, Layer l, int jobs, cudaStream_t s);
void checkExpertTarget(int sm);

template<bool Single>
inline void tensorExperts(Work w, Layer l, int n, int jobs, cudaStream_t s) {
#if FASTLLM_NANO_SM7X == 75
    if constexpr (Single) w.corrections = reinterpret_cast<short *>(w.sharedUp);
    if (w.corrections) packLatent(w, n, s);
#endif
    runExperts(w, l, jobs, s, nullptr, Single, w.corrections);
}

} // namespace fastllm::mistral5
