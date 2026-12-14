#pragma once
#include "fastllm-cuda.cuh"
#include "gguf.h"

template <ggml_type type, typename OType, int StoreMode = 0>
void mul_mat_vec_q_cuda(
    const void * vx, const void * vy, OType * dst, const char * ids_data,
    const int ncols_x, const int nrows_x, const int nrows_y, const int ncols_y, const int nrows_dst,
    const int ne2, const uint64_t nb02, const uint64_t nb12, const uint64_t nb2, const int64_t ids_nb0,
    cudaStream_t stream);

void FastllmGgufQ5KGroupedGemv(const void *weights, const void *input,
        void *output, fastllm::DataType dtype, int groups, int columns, int rows,
        int padded, int tokens, cudaStream_t stream);

bool FastllmGgufQ5KPair(const void *w0, const void *w1, const void *input, void *y0, void *y1,
                         int tokens, int n0, int n1, cudaStream_t stream);

// Internal launch descriptors; all jobs have the same weight/output format and
// input. Unequal output widths are mapped to contiguous CTA ranges.
constexpr int FastllmGgufMaxSharedJobs = 8;
struct FastllmGgufSharedMmvqJob {
    const void *weight;
    void *output;
    int rows, blockEnd;
};
struct FastllmGgufSharedMmvqBatch {
    FastllmGgufSharedMmvqJob jobs[FastllmGgufMaxSharedJobs];
    int count = 0;
};
template <ggml_type Type, typename Output>
bool FastllmGgufSharedMmvq(const FastllmGgufSharedMmvqBatch &batch,
        const void *input, int columns, int tokens, cudaStream_t stream);
