// include/basalt/prefill/i8_gemm.hpp - products against int8 matrices on the int8 tensor cores (W8A8, mma m16n8k32 s8).
// Weights and activations are planes of one form: symmetric int8 codes [rows][cols] (16-byte padded), then one FP32
// scale per row, s = amax / 127 over the row, q = rint(x / s) clamped to +-127. A product sums each output in int32
// over the whole K (exact) and scales it once, (float) sum * s_token * s_row, so its bits depend on neither the token
// count nor the kernel that ran it.
#pragma once

#include <cstddef>
#include <cstdint>

namespace fastllm::basalt_i8 {

/// Bytes of a plane of `rows` rows of `cols` values: the codes, then the scales.
size_t plane_bytes(int64_t rows, int64_t cols);
/// The scales inside a plane.
float* plane_scales(void* plane, int64_t rows, int64_t cols);

enum class In { F32, F16, BF16 };
/// Rounds rows of x (`ld` values apart, of type `in`, cols a multiple of 4) into a plane.
void quantize(const void* x, In in, int64_t rows, int64_t cols, int64_t ld, void* plane, void* stream);
/// The same into codes [rows][cols] and scales [rows] given apart (rows r of a larger matrix at codes + r * cols, scales
/// + r), so a matrix can be rounded a row slice at a time.
void quantize_into(const void* x, In in, int64_t rows, int64_t cols, int64_t ld, int8_t* codes, float* scales, void* stream);

/// Store: FP32 outputs; Add: added to the FP32 outputs; StoreBF16: BF16 outputs, the FP32 value rounded to nearest even.
enum class Epilogue { Store, Add, StoreBF16, StoreFP16 };
/// One weight of a segmented product, its output rows dst[t * ld_dst + r] (ld_dst even, >= rows), FP32 or (StoreBF16)
/// BF16.
struct Segment {
    const void* w;   ///< int8 codes [rows][cols] (16-byte aligned)
    int64_t rows;   ///< a multiple of 128
    void* dst;
    int64_t ld_dst;
    /// The row scales when they are not right after the codes (a pack's section), or null.
    const float* scales = nullptr;
    /// Output row r reads weight row row_ids[r] (and its scale) instead of row r, a negative id row 0; at most
    /// kGemvMaxT tokens. Null: row r.
    const int32_t* row_ids = nullptr;
};
constexpr int kMaxSegments = 5;
/// dst[t][r] (=, or += with Add) = s_a[t] s_w[r] sum_k W[r][k] A[t][k], for t < tokens, for up to kMaxSegments weights
/// sharing the activations `act` (a plane of `tokens` rows of w_cols values, w_cols a multiple of 128), in one launch.
/// `ws` (ws_bytes, may be null): device scratch for a split-K product of one weight (the splits' int32 sums, then one
/// pass that adds and scales them), used where the output tiles alone leave SMs idle; the bits are the same either way.
void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, void* stream,
                    void* ws = nullptr, size_t ws_bytes = 0);
/// gemm_segmented for at most kGemvMaxT tokens, a warp per weight row (gemm_segmented takes it there itself).
constexpr int kGemvMaxT = 8;
void gemv_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, void* stream);

}  // namespace fastllm::basalt_i8
