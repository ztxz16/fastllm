#pragma once
// Included inside fastllm_gguf_mmq.
static __device__ __forceinline__ int q8_weight_word(const int8_t *p) {
    // Q8_0 rows guarantee two-byte alignment.
    const auto *h = reinterpret_cast<const uint16_t *>(p);
    return int(uint32_t(h[0]) | (uint32_t(h[1]) << 16));
}

template<bool Weight>
static __global__ void q8_projection_norms(const void *source, float *norms, int rows, int blocks) {
    const int row = blockIdx.x;
    float sum = 0.f;
    for (int word = threadIdx.x; word < 8 * blocks; word += blockDim.x) {
        const int b = word / 8, offset = 4 * (word % 8);
        int q;
        float d;
        if constexpr (Weight) {
            const auto &w = static_cast<const block_q8_0 *>(source)[size_t(row) * blocks + b];
            q = q8_weight_word(w.qs + offset);
            d = __half2float(w.d);
        } else {
            const auto &a = static_cast<const block_q8_1_mmq *>(source)[size_t(b / 4) * rows + row];
            q = reinterpret_cast<const int *>(a.qs + (b % 4) * QK8_1 + offset)[0];
            d = a.d4[b % 4];
        }
        sum += d * d * float(ggml_cuda_dp4a(q, q, 0));
    }
    __shared__ float partial[4];
    sum = warp_reduce_sum(sum);
    if (threadIdx.x % WARP_SIZE == 0) partial[threadIdx.x / WARP_SIZE] = sum;
    __syncthreads();
    if (threadIdx.x == 0) norms[row] = sqrtf((partial[0] + partial[1]) + (partial[2] + partial[3]));
}

static __global__ void refine_q8_bf16_rounding(const block_q8_0 *weight, const block_q8_1_mmq *input,
        float *output, const float *input_norm, const float *weight_norm, int rows, int blocks, int width) {
    const int row = blockIdx.y, column = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x % WARP_SIZE;
    bool near_boundary = false;
    if (column < width) {
        const float value = output[size_t(row) * width + column];
        // Scale the rounding guard by both operand norms so cancellation near zero is covered.
        const float guard = 0x1p-22f * input_norm[row] * weight_norm[column];
        near_boundary = __bfloat16_as_ushort(__float2bfloat16_rn(value - guard)) !=
                        __bfloat16_as_ushort(__float2bfloat16_rn(value + guard));
    }
    unsigned mask = __ballot_sync(0xffffffff, near_boundary);
    while (mask) {
        const int target = column - lane + __ffs(mask) - 1;
        mask &= mask - 1;
        float sum = 0.f;
        // Match the eight-element partial dots and warp reduction of Q8_0 MMVQ.
        for (int b = lane / 4; b < blocks; b += 8) {
            const auto &w = weight[size_t(target) * blocks + b];
            const auto &a = input[size_t(b / 4) * rows + row];
            const int offset = 8 * (lane % 4);
            const int *q = reinterpret_cast<const int *>(a.qs + (b % 4) * QK8_1 + offset);
            int dot = ggml_cuda_dp4a(q8_weight_word(w.qs + offset), q[0], 0);
            dot = ggml_cuda_dp4a(q8_weight_word(w.qs + offset + 4), q[1], dot);
            sum = fmaf(__half2float(w.d) * a.d4[b % 4], float(dot), sum);
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) output[size_t(row) * width + target] = sum;
    }
}
