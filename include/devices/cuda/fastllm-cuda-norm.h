#pragma once
#include <cstdint>

// Raw CUDA overloads with a fixed 256-lane FP32 reduction. Default stream:
// cudaStreamPerThread. The Data API retains its existing reduction selection.
// Selected 16-bit input/output, FP32 norm weights. The optional gate is SiLU-gated
// before the single output cast, as required by the GDN output norm.
bool FastllmCudaRMSNorm(const void *input, const float *weight, const void *gate,
    void *output, int rows, int width, float eps, bool zeroCentered,
    void *stream = nullptr, bool fp16 = false);
// Update 16-bit residual += input before normalization, including its
// residual rounding. Output must not overlap either input allocation.
bool FastllmCudaAddRMSNorm(void *residual, const void *input, const float *weight,
    void *output, int rows, int width, float eps, bool zeroCentered,
    void *stream = nullptr, bool fp16 = false);

// BF16 [rows, 6656] post-norm and residual, optionally followed by the next pre-norm.
void FastllmCudaMusePostNormResidual(const void *projected, void *hidden, const void *postWeight,
        const void *nextWeight, void *normalized, int rows, float postEps, float nextEps);

// BF16 [rows, 6656] post-norm, residual, next pre-norm, and bit-exact CUTLASS FP8 block-128 quantization.
void FastllmCudaMusePostNormResidualToFp8(const void *projected, void *hidden, const void *postWeight,
        const void *nextWeight, void *quantOut, float *scalesOut, int rows, float postEps, float nextEps);

// BF16 [rows, 6656] exact 1024-lane RMSNorm fused with CUTLASS FP8 block-128 quantization.
void FastllmCudaMuseRMSNorm6656ToFp8(const void *input, const void *weight,
        void *quantOut, float *scalesOut, int rows, float eps);

// BF16 in-place input[r, c] *= bf16(sigmoid(gate[r, gateOffset + c])) with strided gate buffer.
void FastllmCudaMuseSigmoidMulToStrided(void *input, const void *gate,
        int rows, int cols, int gateStride, int gateOffset);

// Each span describes a contiguous part of the packed prefill. Physical K and
// V page numbers can differ. Keep the map within the kernel argument budget.
struct FastllmMusePageMap {
    static constexpr int capacity = 128;
    struct Span { int end, keyBase, valueBase; };
    Span spans[capacity];
    int count;
};

// For single-token decode, page indices and offsets live in separate arrays.
// Verification instead supplies absolute physical token slots.
struct FastllmMuseDecodeSlots {
    const int *offsets = nullptr;
    int pageLen = 0;
    int pages = 0;
};
void FastllmCudaMuseFractionalKV(void *key, void *value, int heads);
// Q remains head-major. When pages are supplied, K and V point at the cache pools.
void FastllmCudaMusePrefillQkv(const void *packed, const void *positions, const void *qNorm, const void *kNorm,
        void *q, void *k, void *v, int tokens, int heads, int kvHeads, int rotaryDim,
        float eps, float theta, float ropeScale, const FastllmMusePageMap *pages = nullptr, int packedStride = 0,
        const int *physicalSlots = nullptr, bool fractionalKV = false,
        FastllmMuseDecodeSlots decode = {});

namespace fastllm { class Data; }

// GQA-16 paged attention, split-K reduction and gate. For a packed
// verification/prompt, qSizes is the query prefix sum for each request.
// Single-token decode passes nullptr and has one row per request.
bool FastllmCudaMusePagedAttentionGated(
        fastllm::Data &workspace,
        const void *normalizedQ, int qTokens, const int32_t *qSizes, int requests,
        const void *qkv, const void *pagedK, const void *pagedV,
        const int32_t *pageSizes, const int32_t *pageIndexs, const int32_t *lastPageLens,
        void *outBf16, void *outFp8, float *outScales,
        int batch, int kvHeads, int qkvStride, int gateOffset,
        int pageLen, int windowLeft, float scale, bool fuseFp8Quant);
