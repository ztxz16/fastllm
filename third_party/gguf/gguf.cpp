#include <map>
#include <limits>
#include <fstream>
#include <memory>
#include <stdexcept>

#include <assert.h>
#include "gguf.h"
#include "ggufdirectmerge.h"

typedef uint16_t ggml_fp16_t;
GGML_API float       ggml_fp16_to_fp32(ggml_fp16_t);
GGML_API ggml_fp16_t ggml_fp32_to_fp16(float);
GGML_API void        ggml_fp16_to_fp32_row(const ggml_fp16_t *, float *, int64_t);
GGML_API void        ggml_fp32_to_fp16_row(const float *, ggml_fp16_t *, int64_t);

// google brain half-precision bfloat16
typedef struct { uint16_t bits; } ggml_bf16_t;
GGML_API ggml_bf16_t ggml_fp32_to_bf16(float);
GGML_API float       ggml_bf16_to_fp32(ggml_bf16_t);  // consider just doing << 16
GGML_API void        ggml_bf16_to_fp32_row(const ggml_bf16_t *, float *, int64_t);
GGML_API void        ggml_fp32_to_bf16_row_ref(const float *, ggml_bf16_t *, int64_t);
GGML_API void        ggml_fp32_to_bf16_row(const float *, ggml_bf16_t *, int64_t);

GGML_API void        ggml_bf16_to_fp32_row(const ggml_bf16_t *bf16, float *fp32, int64_t len) {
    for (int i = 0; i < len; i++) {
        uint32_t x = ((int)bf16[i].bits << 16);
        fp32[i] = *((float*)&x);
    }
}

#if (defined(_MSC_VER) && _MSC_VER <= 1922) || (defined(__GNUC__) && __GNUC__ < 8 && !defined(__clang__))  // VS 2015/2017
std::map <ggml_type, ggml_type_traits> type_traits = {
        // Imported losslessly to native compact FP4 before execution.
        {GGML_TYPE_MXFP4, {"mxfp4", 32, 17, true, nullptr, GGML_TYPE_Q8_0}},
        {GGML_TYPE_NVFP4, {"nvfp4", 64, 36, true, nullptr, GGML_TYPE_Q8_0}},
        {GGML_TYPE_MXFP8, {"mxfp8", QK_MXFP8, sizeof(block_mxfp8), true,
            nullptr, GGML_TYPE_Q8_0, (ggml_to_float_t) dequantize_row_mxfp8}},
        {GGML_TYPE_I8, {/* type_name */"i8", /* blck_size */1,
            /* type_size */ sizeof(int8_t),/* is_quantized */  false,
        }},
        {GGML_TYPE_I16, {/* type_name */"i16", /* blck_size */1,
            /* type_size */ sizeof(int16_t),/* is_quantized */  false,
        }},
        {GGML_TYPE_I32, {/* type_name */"i32", /* blck_size */1,
            /* type_size */ sizeof(int32_t),/* is_quantized */  false,
        }},
        {GGML_TYPE_I64, {/* type_name */"i64", /* blck_size */1,
            /* type_size */ sizeof(int64_t),/* is_quantized */  false,
        }},
        {GGML_TYPE_F64, {/* type_name */"f64", /* blck_size */1,
            /* type_size */ sizeof(double),/* is_quantized */  false,
        }},
        {GGML_TYPE_F32, {/* type_name */"f32", /* blck_size */1,
            /* type_size */ sizeof(float),/* is_quantized */  false,
        }},
        {GGML_TYPE_F16, ggml_type_traits{/* type_name */"f16", /* blck_size */1,
            /* type_size */ sizeof(ggml_fp16_t),/* is_quantized */  false,
            nullptr, GGML_TYPE_F32,
            /* to_float */ (ggml_to_float_t) ggml_fp16_to_fp32_row,
            // .from_float_ref           = (ggml_from_float_t) ggml_fp32_to_fp16_row,
        }},
        {GGML_TYPE_Q2_0, ggml_type_traits{/* type_name */"q2_0", /* blck_size */QK2_0,
            /* type_size */ sizeof(block_q2_0), /* is_quantized */ true,
            /* vec_dot */ ggml_vec_dot_q2_0_q8_0,
            /* vec_dot_type */ GGML_TYPE_Q8_0,
            /* to_float */ (ggml_to_float_t) dequantize_row_q2_0,
        }},
        {GGML_TYPE_Q4_0, ggml_type_traits{/* type_name */"q4_0", /* blck_size */QK4_0,
            /* type_size */ sizeof(block_q4_0),/* is_quantized */  true,
            nullptr, GGML_TYPE_F32,
            /* to_float */ (ggml_to_float_t) dequantize_row_q4_0,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q4_0_ref,
        }},
        {GGML_TYPE_Q4_1, ggml_type_traits{/* type_name */"q4_1", /* blck_size */QK4_1,
            /* type_size */ sizeof(block_q4_1),/* is_quantized */  true,
            nullptr, GGML_TYPE_F32,
            /* to_float */ (ggml_to_float_t) dequantize_row_q4_1,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q4_1_ref,
        }},
        {GGML_TYPE_Q5_0, ggml_type_traits{/* type_name */"q5_0", /* blck_size */QK5_0,
            /* type_size */ sizeof(block_q5_0),/* is_quantized */  true,
            nullptr, GGML_TYPE_F32,
            /* to_float */ (ggml_to_float_t) dequantize_row_q5_0,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q5_0_ref,
        }},
        {GGML_TYPE_Q5_1, ggml_type_traits{/* type_name */"q5_1", /* blck_size */QK5_1,
            /* type_size */ sizeof(block_q5_1),/* is_quantized */  true,
            nullptr, GGML_TYPE_F32,
            /* to_float */ (ggml_to_float_t) dequantize_row_q5_1,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q5_1_ref,
        }},
        {GGML_TYPE_Q8_0, ggml_type_traits{/* type_name */"q8_0", /* blck_size */QK8_0,
            /* type_size */ sizeof(block_q8_0),/* is_quantized */  true,
            nullptr, GGML_TYPE_F32,
            /* to_float */ (ggml_to_float_t) dequantize_row_q8_0,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q8_0_ref,
        }},
        {GGML_TYPE_Q8_1, {/* type_name */"q8_1", /* blck_size */QK8_1,
            /* type_size */ sizeof(block_q8_1),/* is_quantized */  true,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q8_1_ref,
        }},
        {GGML_TYPE_Q2_K, ggml_type_traits{/* type_name */"q2_K", /* blck_size */QK_K,
            /* type_size */ sizeof(block_q2_K),/* is_quantized */  true,
            /* vec_dot */ ggml_vec_dot_q2_K_q8_K,
            /* vec_dot_type */ GGML_TYPE_Q8_K,
            /* to_float */ (ggml_to_float_t) dequantize_row_q2_K,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q2_K_ref,
        }},
        {GGML_TYPE_Q2_K_R4, {/* type_name */"q2_k_r4", /* blck_size */QK_K,
            /* type_size */ sizeof(block_q2_K),/* is_quantized */  true,
            /* vec_dot */ nullptr,
            /* vec_dot_type */ GGML_TYPE_Q8_K
            // .to_float                 = (ggml_to_float_t) dequantize_row_q2_K,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q2_K_ref,
        }},
        {GGML_TYPE_Q3_K, ggml_type_traits{/* type_name */"q3_K", /* blck_size */QK_K,
            /* type_size */ sizeof(block_q3_K),/* is_quantized */  true,
            /* vec_dot */ ggml_vec_dot_q3_K_q8_K,
            /* vec_dot_type */ GGML_TYPE_Q8_K,
            /* to_float */ (ggml_to_float_t) dequantize_row_q3_K,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q3_K_ref,
        }},
        {GGML_TYPE_Q3_K_R4, {/* type_name */"q3_k_r4", /* blck_size */QK_K,
            /* type_size */ sizeof(block_q3_K),/* is_quantized */  true,
            /* vec_dot */ nullptr,
            /* vec_dot_type */ GGML_TYPE_Q8_K
            // .to_float                 = (ggml_to_float_t) dequantize_row_q2_K,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q2_K_ref,
        }},
        {GGML_TYPE_Q4_K, ggml_type_traits{/* type_name */"q4_K", /* blck_size */QK_K,
            /* type_size */ sizeof(block_q4_K),/* is_quantized */  true,
            /* vec_dot */ ggml_vec_dot_q4_K_q8_K,
            /* vec_dot_type */ GGML_TYPE_Q8_K,
            /* to_float */ (ggml_to_float_t) dequantize_row_q4_K,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q4_K_ref,
        }},
        {GGML_TYPE_Q4_K_R4, {/* type_name */"q4_k_r4", /* blck_size */QK_K,
            /* type_size */ sizeof(block_q4_K),/* is_quantized */  true,
            /* vec_dot */ nullptr,
            /* vec_dot_type */ GGML_TYPE_Q8_K32
            // .to_float                 = (ggml_to_float_t) dequantize_row_q2_K,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q2_K_ref,
        }},
        {GGML_TYPE_Q5_K, ggml_type_traits{/* type_name */"q5_K", /* blck_size */QK_K,
            /* type_size */ sizeof(block_q5_K),/* is_quantized */  true,
            /* vec_dot */ ggml_vec_dot_q5_K_q8_K,
            /* vec_dot_type */ GGML_TYPE_Q8_K,
            /* to_float */ (ggml_to_float_t) dequantize_row_q5_K,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q5_K_ref,
        }},
        {GGML_TYPE_Q5_K_R4, {/* type_name */"q5_k_r4", /* blck_size */QK_K,
            /* type_size */ sizeof(block_q5_K),/* is_quantized */  true,
            /* vec_dot */ nullptr,
            /* vec_dot_type */ GGML_TYPE_Q8_K32
            // .to_float                 = (ggml_to_float_t) dequantize_row_q2_K,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q2_K_ref,
        }},
        {GGML_TYPE_Q6_K, ggml_type_traits{/* type_name */"q6_K", /* blck_size */QK_K,
            /* type_size */ sizeof(block_q6_K),/* is_quantized */  true,
            /* vec_dot */ ggml_vec_dot_q6_K_q8_K,
            /* vec_dot_type */ GGML_TYPE_Q8_K,
            /* to_float */ (ggml_to_float_t) dequantize_row_q6_K,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q6_K_ref,
        }},
        {GGML_TYPE_Q6_K_R4, {/* type_name */"q6_k_r4", /* blck_size */QK_K,
            /* type_size */ sizeof(block_q6_K),/* is_quantized */  true,
            /* vec_dot */ nullptr,
            /* vec_dot_type */ GGML_TYPE_Q8_K
            // .to_float                 = (ggml_to_float_t) dequantize_row_q2_K,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q2_K_ref,
        }},
        {GGML_TYPE_IQ2_XXS, ggml_type_traits{/* type_name */"iq2_xxs", /* blck_size */QK_K,
            /* type_size */ sizeof(block_iq2_xxs),/* is_quantized */  true,
            /* vec_dot */ ggml_vec_dot_iq2_xxs_q8_K,
            /* vec_dot_type */ GGML_TYPE_Q8_K,
            /* to_float */ (ggml_to_float_t) dequantize_row_iq2_xxs,
            // .from_float_ref           = nullptr,
        }},
        {GGML_TYPE_IQ2_XXS_R4, {/* type_name */"iq2_xxs_r4", /* blck_size */QK_K,
            /* type_size */ sizeof(block_iq2_xxs),/* is_quantized */  true,
            /* vec_dot */ nullptr,
            /* vec_dot_type */ GGML_TYPE_Q8_K
            // .to_float                 = (ggml_to_float_t) dequantize_row_q2_K,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q2_K_ref,
        }},
        {GGML_TYPE_IQ2_XS, ggml_type_traits{/* type_name */"iq2_xs", /* blck_size */QK_K,
            /* type_size */ sizeof(block_iq2_xs),/* is_quantized */  true,
            /* vec_dot */ ggml_vec_dot_iq2_xs_q8_K,
            /* vec_dot_type */ GGML_TYPE_Q8_K,
            /* to_float */ (ggml_to_float_t) dequantize_row_iq2_xs,
            // .from_float_ref           = nullptr,
        }},
        {GGML_TYPE_IQ3_XXS, ggml_type_traits{/* type_name */"iq3_xxs", /* blck_size */QK_K,
            /* type_size */ sizeof(block_iq3_xxs),/* is_quantized */  true,
            /* vec_dot */ ggml_vec_dot_iq3_xxs_q8_K,
            /* vec_dot_type */ GGML_TYPE_Q8_K,
            /* to_float */ (ggml_to_float_t) dequantize_row_iq3_xxs,
            // .from_float_ref           = (ggml_from_float_t)quantize_row_iq3_xxs_ref,
        }},
        {GGML_TYPE_IQ3_S, ggml_type_traits{/* type_name */"iq3_s", /* blck_size */QK_K,
            /* type_size */ sizeof(block_iq3_s),/* is_quantized */  true,
            /* vec_dot */ ggml_vec_dot_iq3_s_q8_K,
            /* vec_dot_type */ GGML_TYPE_Q8_K,
            /* to_float */ (ggml_to_float_t) dequantize_row_iq3_s,
            // .from_float_ref           = (ggml_from_float_t)quantize_row_iq3_s_ref,
        }},
        {GGML_TYPE_IQ2_S, ggml_type_traits{/* type_name */"iq2_s", /* blck_size */QK_K,
            /* type_size */ sizeof(block_iq2_s),/* is_quantized */  true,
            /* vec_dot */ ggml_vec_dot_iq2_s_q8_K,
            /* vec_dot_type */ GGML_TYPE_Q8_K,
            /* to_float */ (ggml_to_float_t) dequantize_row_iq2_s,
            // .from_float_ref           = (ggml_from_float_t)quantize_row_iq2_s_ref,
        }},
        {GGML_TYPE_IQ1_S, ggml_type_traits{/* type_name */"iq1_s", /* blck_size */QK_K,
            /* type_size */ sizeof(block_iq1_s),/* is_quantized */  true,
            /* vec_dot */ nullptr,
            /* vec_dot_type */ GGML_TYPE_F32,
            /* to_float */ (ggml_to_float_t) dequantize_row_iq1_s,
            // .from_float_ref           = nullptr,
        }},
        {GGML_TYPE_IQ1_M, ggml_type_traits{/* type_name */"iq1_m", /* blck_size */QK_K,
            /* type_size */ sizeof(block_iq1_m),/* is_quantized */  true,
            /* vec_dot */ nullptr,
            /* vec_dot_type */ GGML_TYPE_F32,
            /* to_float */ (ggml_to_float_t) dequantize_row_iq1_m,
            // .from_float_ref           = nullptr,
        }},
        {GGML_TYPE_IQ4_NL, ggml_type_traits{/* type_name */"iq4_nl", /* blck_size */QK4_NL,
            /* type_size */ sizeof(block_iq4_nl),/* is_quantized */  true,
            nullptr, GGML_TYPE_F32,
            /* to_float */ (ggml_to_float_t) dequantize_row_iq4_nl,
            // .from_float_ref           = (ggml_from_float_t)quantize_row_iq4_nl_ref,
        }},
        {GGML_TYPE_IQ4_XS, ggml_type_traits{/* type_name */"iq4_xs", /* blck_size */QK_K,
            /* type_size */ sizeof(block_iq4_xs),/* is_quantized */  true,
            ggml_vec_dot_iq4_xs_q8_K, GGML_TYPE_Q8_K,
            /* to_float */ (ggml_to_float_t) dequantize_row_iq4_xs,
            // .from_float_ref           = (ggml_from_float_t)quantize_row_iq4_xs_ref,
        }},
        {GGML_TYPE_Q8_K, {/* type_name */"q8_K", /* blck_size */QK_K,
            /* type_size */ sizeof(block_q8_K),/* is_quantized */  true,
        }},
        {GGML_TYPE_BF16, {/* type_name */"bf16", /* blck_size */1,
            /* type_size */ sizeof(ggml_bf16_t),/* is_quantized */  false,
            // .to_float                 = (ggml_to_float_t) ggml_bf16_to_fp32_row,
            // .from_float_ref           = (ggml_from_float_t) ggml_fp32_to_bf16_row_ref,
        }},
        {GGML_TYPE_TQ1_0, {/* type_name */"tq1_0", /* blck_size */QK_K,
            /* type_size */ sizeof(block_tq1_0),/* is_quantized */  true,
            // .to_float                 = (ggml_to_float_t) dequantize_row_tq1_0,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_tq1_0_ref,
        }},
        {GGML_TYPE_TQ2_0, {/* type_name */"tq2_0", /* blck_size */QK_K,
            /* type_size */ sizeof(block_tq2_0),/* is_quantized */  true,
            // .to_float                 = (ggml_to_float_t) dequantize_row_tq2_0,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_tq2_0_ref,
        }},
};
#else
std::map <ggml_type, ggml_type_traits> type_traits = {
        {GGML_TYPE_MXFP4, {"mxfp4", 32, 17, true, nullptr, GGML_TYPE_Q8_0}},
        {GGML_TYPE_NVFP4, {"nvfp4", 64, 36, true, nullptr, GGML_TYPE_Q8_0}},
        {GGML_TYPE_MXFP8, {"mxfp8", QK_MXFP8, sizeof(block_mxfp8), true,
            nullptr, GGML_TYPE_Q8_0, (ggml_to_float_t) dequantize_row_mxfp8}},
        {GGML_TYPE_I8, {
            .type_name                = "i8",
            .blck_size                = 1,
            .type_size                = sizeof(int8_t),
            .is_quantized             = false,
        }},
        {GGML_TYPE_I16, {
            .type_name                = "i16",
            .blck_size                = 1,
            .type_size                = sizeof(int16_t),
            .is_quantized             = false,
        }},
        {GGML_TYPE_I32, {
            .type_name                = "i32",
            .blck_size                = 1,
            .type_size                = sizeof(int32_t),
            .is_quantized             = false,
        }},
        {GGML_TYPE_I64, {
            .type_name                = "i64",
            .blck_size                = 1,
            .type_size                = sizeof(int64_t),
            .is_quantized             = false,
        }},
        {GGML_TYPE_F64, {
            .type_name                = "f64",
            .blck_size                = 1,
            .type_size                = sizeof(double),
            .is_quantized             = false,
        }},
        {GGML_TYPE_F32, {
            .type_name                = "f32",
            .blck_size                = 1,
            .type_size                = sizeof(float),
            .is_quantized             = false,
        }},
        {GGML_TYPE_F16, ggml_type_traits{
            .type_name                = "f16",
            .blck_size                = 1,
            .type_size                = sizeof(ggml_fp16_t),
            .is_quantized             = false,
            .to_float                 = (ggml_to_float_t) ggml_fp16_to_fp32_row,
            // .from_float_ref           = (ggml_from_float_t) ggml_fp32_to_fp16_row,
        }},
        {GGML_TYPE_Q2_0, ggml_type_traits{
            .type_name                = "q2_0",
            .blck_size                = QK2_0,
            .type_size                = sizeof(block_q2_0),
            .is_quantized             = true,
            .vec_dot                  = ggml_vec_dot_q2_0_q8_0,
            .vec_dot_type             = GGML_TYPE_Q8_0,
            .to_float                 = (ggml_to_float_t) dequantize_row_q2_0,
        }},
        {GGML_TYPE_Q4_0, ggml_type_traits{
            .type_name                = "q4_0",
            .blck_size                = QK4_0,
            .type_size                = sizeof(block_q4_0),
            .is_quantized             = true,
            .to_float                 = (ggml_to_float_t) dequantize_row_q4_0,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q4_0_ref,
        }},
        {GGML_TYPE_Q4_1, ggml_type_traits{
            .type_name                = "q4_1",
            .blck_size                = QK4_1,
            .type_size                = sizeof(block_q4_1),
            .is_quantized             = true,
            .to_float                 = (ggml_to_float_t) dequantize_row_q4_1,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q4_1_ref,
        }},
        {GGML_TYPE_Q5_0, ggml_type_traits{
            .type_name                = "q5_0",
            .blck_size                = QK5_0,
            .type_size                = sizeof(block_q5_0),
            .is_quantized             = true,
            .vec_dot                  = ggml_vec_dot_q5_0_q8_0,
            .vec_dot_type             = GGML_TYPE_Q8_0,
            .to_float                 = (ggml_to_float_t) dequantize_row_q5_0,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q5_0_ref,
        }},
        {GGML_TYPE_Q5_1, ggml_type_traits{
            .type_name                = "q5_1",
            .blck_size                = QK5_1,
            .type_size                = sizeof(block_q5_1),
            .is_quantized             = true,
            .vec_dot                  = ggml_vec_dot_q5_1_q8_1,
            .vec_dot_type             = GGML_TYPE_Q8_1,
            .to_float                 = (ggml_to_float_t) dequantize_row_q5_1,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q5_1_ref,
        }},
        {GGML_TYPE_Q8_0, ggml_type_traits{
            .type_name                = "q8_0",
            .blck_size                = QK8_0,
            .type_size                = sizeof(block_q8_0),
            .is_quantized             = true,
            .vec_dot                  = ggml_vec_dot_q8_0_q8_0,
            .vec_dot_type             = GGML_TYPE_Q8_0,
            .to_float                 = (ggml_to_float_t) dequantize_row_q8_0,
            .from_float_ref           = (ggml_from_float_t) quantize_row_q8_0_ref,
        }},
        {GGML_TYPE_Q8_1, {
            .type_name                = "q8_1",
            .blck_size                = QK8_1,
            .type_size                = sizeof(block_q8_1),
            .is_quantized             = true,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q8_1_ref,
        }},
        {GGML_TYPE_Q2_K, ggml_type_traits{
            .type_name                = "q2_K",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_q2_K),
            .is_quantized             = true,
            .vec_dot                  = ggml_vec_dot_q2_K_q8_K,
            .vec_dot_type             = GGML_TYPE_Q8_K,
            .to_float                 = (ggml_to_float_t) dequantize_row_q2_K,
            .from_float_ref           = (ggml_from_float_t) quantize_row_q2_K_ref,
        }},
        {GGML_TYPE_Q2_K_R4, {
            .type_name                = "q2_k_r4",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_q2_K),
            .is_quantized             = true,
            .vec_dot                  = nullptr,
            .vec_dot_type             = GGML_TYPE_Q8_K
            // .to_float                 = (ggml_to_float_t) dequantize_row_q2_K,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q2_K_ref,
        }},
        {GGML_TYPE_Q3_K, ggml_type_traits{
            .type_name                = "q3_K",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_q3_K),
            .is_quantized             = true,
            .vec_dot                  = ggml_vec_dot_q3_K_q8_K,
            .vec_dot_type             = GGML_TYPE_Q8_K,
            .to_float                 = (ggml_to_float_t) dequantize_row_q3_K,
            .from_float_ref           = (ggml_from_float_t) quantize_row_q3_K_ref,
        }},
        {GGML_TYPE_Q3_K_R4, {
            .type_name                = "q3_k_r4",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_q3_K),
            .is_quantized             = true,
            .vec_dot                  = nullptr,
            .vec_dot_type             = GGML_TYPE_Q8_K
            // .to_float                 = (ggml_to_float_t) dequantize_row_q2_K,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q2_K_ref,
        }},
        {GGML_TYPE_Q4_K, ggml_type_traits{
            .type_name                = "q4_K",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_q4_K),
            .is_quantized             = true,
            .vec_dot                  = ggml_vec_dot_q4_K_q8_K,
            .vec_dot_type             = GGML_TYPE_Q8_K,
            .to_float                 = (ggml_to_float_t) dequantize_row_q4_K,
            .from_float_ref           = (ggml_from_float_t) quantize_row_q4_K_ref,
        }},
        {GGML_TYPE_Q4_K_R4, {
            .type_name                = "q4_k_r4",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_q4_K),
            .is_quantized             = true,
            .vec_dot                  = nullptr,
            .vec_dot_type             = GGML_TYPE_Q8_K32
            // .to_float                 = (ggml_to_float_t) dequantize_row_q2_K,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q2_K_ref,
        }},
        {GGML_TYPE_Q5_K, ggml_type_traits{
            .type_name                = "q5_K",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_q5_K),
            .is_quantized             = true,
            .vec_dot                  = ggml_vec_dot_q5_K_q8_K,
            .vec_dot_type             = GGML_TYPE_Q8_K,
            .to_float                 = (ggml_to_float_t) dequantize_row_q5_K,
            .from_float_ref           = (ggml_from_float_t) quantize_row_q5_K_ref,
        }},
        {GGML_TYPE_Q5_K_R4, {
            .type_name                = "q5_k_r4",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_q5_K),
            .is_quantized             = true,
            .vec_dot                  = nullptr,
            .vec_dot_type             = GGML_TYPE_Q8_K32
            // .to_float                 = (ggml_to_float_t) dequantize_row_q2_K,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q2_K_ref,
        }},
        {GGML_TYPE_Q6_K, ggml_type_traits{
            .type_name                = "q6_K",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_q6_K),
            .is_quantized             = true,
            .vec_dot                  = ggml_vec_dot_q6_K_q8_K,
            .vec_dot_type             = GGML_TYPE_Q8_K,
            .to_float                 = (ggml_to_float_t) dequantize_row_q6_K,
            .from_float_ref           = (ggml_from_float_t) quantize_row_q6_K_ref,
        }},
        {GGML_TYPE_Q6_K_R4, {
            .type_name                = "q6_k_r4",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_q6_K),
            .is_quantized             = true,
            .vec_dot                  = nullptr,
            .vec_dot_type             = GGML_TYPE_Q8_K
            // .to_float                 = (ggml_to_float_t) dequantize_row_q2_K,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q2_K_ref,
        }},
        {GGML_TYPE_IQ2_XXS, ggml_type_traits{
            .type_name                = "iq2_xxs",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_iq2_xxs),
            .is_quantized             = true,
            .vec_dot                  = ggml_vec_dot_iq2_xxs_q8_K,
            .vec_dot_type             = GGML_TYPE_Q8_K,
            .to_float                 = (ggml_to_float_t) dequantize_row_iq2_xxs,
            // .from_float_ref           = nullptr,
        }},
        {GGML_TYPE_IQ2_XXS_R4, {
            .type_name                = "iq2_xxs_r4",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_iq2_xxs),
            .is_quantized             = true,
            .vec_dot                  = nullptr,
            .vec_dot_type             = GGML_TYPE_Q8_K,
            // .to_float                 = (ggml_to_float_t) dequantize_row_q2_K,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q2_K_ref,
        }},
        {GGML_TYPE_IQ2_XS, {
            .type_name                = "iq2_xs",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_iq2_xs),
            .is_quantized             = true,
            .vec_dot                  = ggml_vec_dot_iq2_xs_q8_K,
            .vec_dot_type             = GGML_TYPE_Q8_K,
            .to_float                 = (ggml_to_float_t) dequantize_row_iq2_xs,
            // .from_float_ref           = nullptr,
        }},
        {GGML_TYPE_IQ2_XS_R4, {
            .type_name                = "iq2_xs_r4",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_iq2_xs),
            .is_quantized             = true,
            .vec_dot                  = nullptr,
            .vec_dot_type             = GGML_TYPE_Q8_K,
            // .to_float                 = (ggml_to_float_t) dequantize_row_q2_K,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_q2_K_ref,
        }},
        {GGML_TYPE_IQ3_XXS, {
            .type_name                = "iq3_xxs",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_iq3_xxs),
            .is_quantized             = true,
            .vec_dot                  = ggml_vec_dot_iq3_xxs_q8_K,
            .vec_dot_type             = GGML_TYPE_Q8_K,
            .to_float                 = (ggml_to_float_t) dequantize_row_iq3_xxs,
            // .from_float_ref           = (ggml_from_float_t)quantize_row_iq3_xxs_ref,
        }},
        {GGML_TYPE_IQ3_XXS_R4, {
            .type_name                = "iq3_xxs_r4",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_iq3_xxs),
            .is_quantized             = true,
            .vec_dot                  = nullptr,
            .vec_dot_type             = GGML_TYPE_Q8_K,
            // R4 interleaves four rows and cannot use the plain IQ decoder.
            .to_float                 = nullptr,
            // .from_float_ref           = (ggml_from_float_t)quantize_row_iq3_xxs_ref,
        }},
        {GGML_TYPE_IQ3_S, {
            .type_name                = "iq3_s",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_iq3_s),
            .is_quantized             = true,
            .vec_dot                  = ggml_vec_dot_iq3_s_q8_K,
            .vec_dot_type             = GGML_TYPE_Q8_K,
            .to_float                 = (ggml_to_float_t) dequantize_row_iq3_s,
            // .from_float_ref           = (ggml_from_float_t)quantize_row_iq3_s_ref,
        }},
        {GGML_TYPE_IQ2_S, {
            .type_name                = "iq2_s",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_iq2_s),
            .is_quantized             = true,
            .vec_dot                  = ggml_vec_dot_iq2_s_q8_K,
            .vec_dot_type             = GGML_TYPE_Q8_K,
            .to_float                 = (ggml_to_float_t) dequantize_row_iq2_s,
            // .from_float_ref           = (ggml_from_float_t)quantize_row_iq2_s_ref,
        }},
        {GGML_TYPE_IQ2_S_R4, {
            .type_name                = "iq2_s_r4",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_iq2_s),
            .is_quantized             = true,
            .vec_dot                  = nullptr,
            .vec_dot_type             = GGML_TYPE_Q8_K,
            // R4 interleaves four rows and cannot use the plain IQ decoder.
            .to_float                 = nullptr,
            // .from_float_ref           = nullptr,
        }},
        {GGML_TYPE_IQ1_S, {
            .type_name                = "iq1_s",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_iq1_s),
            .is_quantized             = true,
            .vec_dot                  = ggml_vec_dot_iq1_s_q8_K,
            .vec_dot_type             = GGML_TYPE_Q8_K,
            .to_float                 = (ggml_to_float_t) dequantize_row_iq1_s,
            // .from_float_ref           = nullptr,
        }},
        {GGML_TYPE_IQ1_M, {
            .type_name                = "iq1_m",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_iq1_m),
            .is_quantized             = true,
            .vec_dot                  = ggml_vec_dot_iq1_m_q8_K,
            .vec_dot_type             = GGML_TYPE_Q8_K,
            .to_float                 = (ggml_to_float_t) dequantize_row_iq1_m,
            // .from_float_ref           = nullptr,
        }},
        {GGML_TYPE_IQ4_NL, {
            .type_name                = "iq4_nl",
            .blck_size                = QK4_NL,
            .type_size                = sizeof(block_iq4_nl),
            .is_quantized             = true,
            .vec_dot                  = ggml_vec_dot_iq4_nl_q8_0,
            .vec_dot_type             = GGML_TYPE_Q8_0,
            .to_float                 = (ggml_to_float_t) dequantize_row_iq4_nl,
            // .from_float_ref           = (ggml_from_float_t)quantize_row_iq4_nl_ref,
        }},
        {GGML_TYPE_IQ4_XS, {
            .type_name                = "iq4_xs",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_iq4_xs),
            .is_quantized             = true,
            .vec_dot                  = ggml_vec_dot_iq4_xs_q8_K,
            .vec_dot_type             = GGML_TYPE_Q8_K,
            .to_float                 = (ggml_to_float_t) dequantize_row_iq4_xs,
            // .from_float_ref           = (ggml_from_float_t)quantize_row_iq4_xs_ref,
        }},
        {GGML_TYPE_Q8_K, {
            .type_name                = "q8_K",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_q8_K),
            .is_quantized             = true,
        }},
        {GGML_TYPE_Q8_K32, {
            .type_name                = "q8_K",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_q8_K),
            .is_quantized             = true,
        }},
        {GGML_TYPE_BF16, {
            .type_name                = "bf16",
            .blck_size                = 1,
            .type_size                = sizeof(ggml_bf16_t),
            .is_quantized             = false,
            .to_float                 = (ggml_to_float_t) ggml_bf16_to_fp32_row,
            // .from_float_ref           = (ggml_from_float_t) ggml_fp32_to_bf16_row_ref,
        }},
        {GGML_TYPE_TQ1_0, {
            .type_name                = "tq1_0",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_tq1_0),
            .is_quantized             = true,
            // .to_float                 = (ggml_to_float_t) dequantize_row_tq1_0,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_tq1_0_ref,
        }},
        {GGML_TYPE_TQ2_0, {
            .type_name                = "tq2_0",
            .blck_size                = QK_K,
            .type_size                = sizeof(block_tq2_0),
            .is_quantized             = true,
            // .to_float                 = (ggml_to_float_t) dequantize_row_tq2_0,
            // .from_float_ref           = (ggml_from_float_t) quantize_row_tq2_0_ref,
        }},
};
#endif

bool fastllm::GGUFSupportsHostEmbedding(ggml_type type, int64_t columns) {
    const auto it = type_traits.find(type);
    return it != type_traits.end() && it->second.is_quantized &&
        it->second.to_float != nullptr && it->second.type_size > 0 &&
        it->second.blck_size > 0 && columns > 0 && columns % it->second.blck_size == 0;
}

int64_t ggml_blck_size(enum ggml_type type) {
    return type_traits[type].blck_size;
}

size_t ggml_type_size(enum ggml_type type) {
    return type_traits[type].type_size;
}

size_t ggml_row_size(enum ggml_type type, int64_t ne) {
    assert(ne % ggml_blck_size(type) == 0);
    return ggml_type_size(type)*ne/ggml_blck_size(type);
}

double ggml_type_sizef(enum ggml_type type) {
    return ((double)(type_traits[type].type_size))/type_traits[type].blck_size;
}

const char * ggml_type_name(enum ggml_type type) {
    return type < GGML_TYPE_COUNT ? type_traits[type].type_name : "NONE";
}

ggml_from_float_t ggml_type_from_float_ref(enum ggml_type type) {
    return type < GGML_TYPE_COUNT ? type_traits[type].from_float_ref : nullptr;
}

ggml_to_float_t ggml_type_to_float(enum ggml_type type) {
    return type < GGML_TYPE_COUNT ? type_traits[type].to_float : nullptr;
}

ggml_vec_dot_t ggml_type_vec_dot(enum ggml_type type) {
    return type < GGML_TYPE_COUNT ? type_traits[type].vec_dot : nullptr;
}

ggml_type ggml_type_vec_dot_type(enum ggml_type type) {
    return type < GGML_TYPE_COUNT ? type_traits[type].vec_dot_type : GGML_TYPE_Q8_K;
}

bool ggml_is_quantized(enum ggml_type type) {
    return type_traits[type].is_quantized;
}

size_t ggml_nbytes(const struct ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] <= 0) {
            return 0;
        }
    }
    size_t nbytes;
    const size_t blck_size = ggml_blck_size(tensor->type);
    if (blck_size == 1) {
        nbytes = ggml_type_size(tensor->type);
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            nbytes += (tensor->ne[i] - 1)*tensor->nb[i];
        }
    }
    else {
        nbytes = tensor->ne[0]*tensor->nb[0]/blck_size;
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            nbytes += (tensor->ne[i] - 1)*tensor->nb[i];
        }
    }

    return nbytes;
}

size_t ggml_nbytes_pad(const struct ggml_tensor * tensor) {
    return GGML_PAD(ggml_nbytes(tensor), GGML_MEM_ALIGN);
}

namespace fastllm {
    GGUFBuffer::GGUFBuffer (const std::string &fileName) {
        this->fileName = fileName;
        this->f = fopen(fileName.c_str(), "rb");
    }

    GGUFBuffer::~GGUFBuffer () {
        fclose(this->f);
    }

    template <typename T>
    T GGUFBuffer::Read() {
        T v;
        if (fread(&v, 1, sizeof(T), f) != sizeof(T)) {
            ErrorInFastLLM("GGUFBuffer.Read error.\n");
        };
        return v;
    }

    bool GGUFBuffer::ReadBool() {
        int8_t v;
        int ret = fread(&v, 1, 1, f);
        return (v != 0);
    }

    std::string GGUFBuffer::ReadString() {
        uint64_t len = Read <uint64_t> ();
        std::vector <char> v;
        v.resize(len + 5);
        int ret = fread(v.data(), 1, len, f);
        std::string s;
        for (int i = 0; i < len; i++) {
            s += v[i];
        }
        return s;
    }

    void GGUFBuffer::ReadBytes(uint8_t *buffer, uint64_t bytes) {
        if (fread(buffer, 1, bytes, f) != bytes) {
            ErrorInFastLLM("GGUFBuffer.ReadBytes error.\n");
        }
    }

    template uint8_t GGUFBuffer::Read<uint8_t>();
    template uint16_t GGUFBuffer::Read<uint16_t>();
    template uint32_t GGUFBuffer::Read<uint32_t>();
    template uint64_t GGUFBuffer::Read<uint64_t>();
    template int8_t GGUFBuffer::Read<int8_t>();
    template int16_t GGUFBuffer::Read<int16_t>();
    template int32_t GGUFBuffer::Read<int32_t>();
    template int64_t GGUFBuffer::Read<int64_t>();
    template float GGUFBuffer::Read<float>();
    template double GGUFBuffer::Read<double>();

    extern void Float32ToFloat16(float *float32, uint16_t *float16, int len);

    bool GetGGUFDirectMergeLayout(const std::vector<const ReadGGUFTask*> &inputs,
                                  std::vector<int> &dims, uint64_t &bytes) {
        dims.clear();
        bytes = 0;
        if (inputs.size() < 2 || inputs.front() == nullptr) return false;
        const auto &first = inputs.front()->tensor;
        if (first.dims.empty() || first.dims.size() > 2) return false;
        const auto traits = type_traits.find(first.type);
        if (traits == type_traits.end() || traits->second.nrows > 1 ||
            traits->second.row_meta_size != 0 ||
            (traits->second.is_quantized && traits->second.to_float == nullptr)) return false;
        // Formats without a row decoder may already interleave multiple rows;
        // byte strides alone cannot establish safe concatenation boundaries.
        const int64_t block = traits->second.blck_size;
        const size_t unit = traits->second.type_size;
        if (block <= 0 || unit == 0) return false;
        std::vector<int> merged = first.dims;
        int64_t rows = 0;
        uint64_t total = 0;
        for (const auto *input : inputs) {
            if (input == nullptr || input->replaceType !=
                    GGUFWeightReplaceRule::GGUFWeightReplaceDirect) return false;
            const auto &tensor = input->tensor;
            if (tensor.type != first.type || tensor.dims.size() != merged.size()) return false;
            for (size_t d = 0; d < merged.size(); ++d) {
                if (tensor.dims[d] <= 0 || (d != 0 && tensor.dims[d] != merged[d])) return false;
            }
            // Require dense rows containing complete quantization blocks.
            uint64_t stride = unit;
            for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                const int64_t n = d < (int)tensor.dims.size() ?
                    tensor.dims[tensor.dims.size() - 1 - d] : 1;
                if (tensor.ne[d] != n ||
                    (d < (int)tensor.dims.size() && tensor.nb[d] != stride)) return false;
                if (d == 0 && n % block != 0) return false;
                const uint64_t factor = d == 0 ? n / block : n;
                if (factor > std::numeric_limits<uint64_t>::max() / stride) return false;
                stride *= factor;
            }
            if (ggml_nbytes(&tensor) != stride ||
                stride > std::numeric_limits<uint64_t>::max() - total) return false;
            total += stride;
            rows += tensor.dims[0];
            if (rows > std::numeric_limits<int>::max()) return false;
        }
        if (total > std::numeric_limits<size_t>::max()) return false;
        merged[0] = (int)rows;
        dims = std::move(merged);
        bytes = total;
        return true;
    }

    void ReadGGUFTensorBytes(const std::string &fileName, uint64_t offset,
                             uint8_t *destination, uint64_t bytes) {
        struct CloseFile { void operator()(FILE *file) const { fclose(file); } };
        std::unique_ptr<FILE, CloseFile> file(fopen(fileName.c_str(), "rb"));
        if (!file) throw std::runtime_error("Cannot open GGUF weight file: " + fileName);
        if (offset > (uint64_t)std::numeric_limits<int64_t>::max())
            throw std::runtime_error("GGUF weight offset is out of range: " + fileName);
#if defined(_WIN32) || defined(_WIN64)
        const int seekResult = _fseeki64(file.get(), (int64_t)offset, SEEK_SET);
#else
        if (offset > (uint64_t)std::numeric_limits<off_t>::max())
            throw std::runtime_error("GGUF weight offset exceeds platform range: " + fileName);
        const int seekResult = fseeko(file.get(), (off_t)offset, SEEK_SET);
#endif
        if (seekResult != 0) throw std::runtime_error("Cannot seek GGUF weight file: " + fileName);
        while (bytes != 0) {
            const size_t chunk = (size_t)std::min<uint64_t>(bytes, 1ULL << 30);
            if (fread(destination, 1, chunk, file.get()) != chunk)
                throw std::runtime_error("Truncated GGUF weight file: " + fileName);
            destination += chunk;
            bytes -= chunk;
        }
    }

    // Resolve optional tensor-wide scales after collecting every shard. The
    // GGUF names are used here, before tensor/MTP names are remapped.
    std::map<std::string, float> TakeGGUFNVFP4Scales(std::vector<ReadGGUFTask> &tasks) {
        std::map<std::string, float> scales;
        std::set<std::string> matrices;
        for (const auto &task : tasks) {
            if (task.tensor.type == GGML_TYPE_NVFP4) matrices.insert(task.tensor.name);
        }
        tasks.erase(std::remove_if(tasks.begin(), tasks.end(), [&](const ReadGGUFTask &task) {
            if (task.replaceType != GGUFWeightReplaceRule::GGUFWeightReplaceTensorScale) return false;
            if (matrices.count(task.name)) {
                AssertInFastLLM(task.tensor.type == GGML_TYPE_F32 && task.tensor.dims == std::vector<int>{1},
                                "Expected a scalar FP32 GGUF scale: " + task.tensor.name);
                float scale;
                ReadGGUFTensorBytes(task.fileName, task.offset, reinterpret_cast<uint8_t *>(&scale), sizeof(scale));
                AssertInFastLLM(std::isfinite(scale) && scales.emplace(task.name, scale).second,
                                "Invalid or duplicate GGUF NVFP4 scale: " + task.tensor.name);
            }
            return true;
        }), tasks.end());
        return scales;
    }

    // A GGUF byte pairs the same column in two half-groups. FastLLM packs
    // adjacent columns, with the even column in the low nibble.
    static void PackGGUFFP4Group(const uint8_t *source, uint8_t *dest, int pairs) {
        for (int j = 0; j < pairs; ++j) {
            dest[j] = (source[2 * j] & 15) | (source[2 * j + 1] << 4);
            dest[pairs + j] = (source[2 * j] >> 4) | (source[2 * j + 1] & 0xf0);
        }
    }

    static void ImportGGUFNVFP4(Data &weight, const ggml_tensor &tensor, const std::string &fileName,
                                uint64_t offset, GGUFWeightReplaceRule::GGUFWeightReplaceType mode, float outer) {
        using Rule = GGUFWeightReplaceRule;
        const bool packed = mode == Rule::GGUFWeightReplaceDirect;
        const bool planar = mode == Rule::GGUFWeightReplacePlanarNVFP4;
        const bool fp32 = mode == Rule::GGUFWeightReplaceForceFP32;
        const bool bf16 = mode == Rule::GGUFWeightReplaceForceBF16;
        AssertInFastLLM(tensor.dims.size() == 2 && tensor.dims[0] > 0 &&
                        tensor.dims[1] > 0 && tensor.dims[1] % 64 == 0 &&
                        (packed || planar || fp32 || bf16 || mode == Rule::GGUFWeightReplaceForceFP16),
                        "Invalid GGUF NVFP4 matrix: " + tensor.name);
        weight.isGGUFData = true;
        if (packed || planar) {
            weight.dataType = planar ? NVFP4_BLOCK_16_E4M3 : NVFP4_BLOCK_16_E4M3_PACKED;
            weight.blockK = 1;
            weight.blockM = 16;
            if (planar) weight.scales = {outer};
        } else {
            weight.dataType = fp32 ? FLOAT32 : bf16 ? BFLOAT16 : FLOAT16;
        }
        weight.Resize(tensor.dims);
        weight.Allocate();

        static const FP8E4M3ToFP32Manager e4m3;
        static constexpr float e2m1[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6, -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
        const size_t blocksPerRow = tensor.dims[1] / 64;
        const size_t sourcePitch = blocksPerRow * 36;
        const size_t destPitch = planar ? tensor.dims[1] / 2 : weight.GetBytes() / tensor.dims[0];
        uint8_t *blockScales = planar ? GetNVFP4ScaleData(weight) : nullptr;
        AssertInFastLLM(!planar || blockScales, "Missing planar NVFP4 scale storage: " + tensor.name);
        const size_t rows = tensor.dims[0];
        const size_t chunkRows = std::min(rows, std::max<size_t>(1, (2U << 20) / sourcePitch));
        std::vector<uint8_t> bytes(chunkRows * sourcePitch);
        for (size_t first = 0; first < rows; first += chunkRows) {
            const size_t count = std::min(chunkRows, rows - first);
            ReadGGUFTensorBytes(fileName, offset + first * sourcePitch, bytes.data(), count * sourcePitch);
            for (size_t r = 0; r < count; ++r) {
                uint8_t *dest = weight.cpuData + (first + r) * destPitch;
                if (packed) {
                    memcpy(dest, &outer, sizeof(outer));
                    dest += sizeof(outer);
                }
                const uint8_t *block = bytes.data() + r * sourcePitch;
                for (size_t b = 0; b < blocksPerRow; ++b, block += 36) {
                    for (int g = 0; g < 4; ++g) {
                        const uint8_t *q = block + 4 + g * 8;
                        if (block[g] & 0x80) throw std::runtime_error("Invalid UE4M3 scale in " + tensor.name);
                        const uint8_t scaleCode = block[g] == 0x7f ? 0 : block[g];
                        if (packed || planar) {
                            PackGGUFFP4Group(q, dest, 4);
                            dest += 8;
                            if (planar) *blockScales++ = scaleCode;
                            else *dest++ = scaleCode;
                        } else {
                            const float scale = e4m3.dict[scaleCode] * outer;
                            float values[16];
                            for (int j = 0; j < 8; ++j) {
                                values[j] = e2m1[q[j] & 15] * scale;
                                values[j + 8] = e2m1[q[j] >> 4] * scale;
                            }
                            if (fp32) {
                                memcpy(dest, values, sizeof(values));
                                dest += sizeof(values);
                            } else {
                                auto *out = reinterpret_cast<uint16_t *>(dest);
                                if (bf16) {
                                    for (int j = 0; j < 16; ++j) out[j] = Float32ToBFloat16RNEBits(values[j]);
                                } else {
                                    Float32ToFloat16(values, out, 16);
                                }
                                dest += 16 * sizeof(uint16_t);
                            }
                        }
                    }
                }
            }
        }
    }

    void WeightImportGGUFTensor(Data* weight, ggml_tensor *tensor, std::string &fileName, uint64_t offset, 
                                GGUFWeightReplaceRule::GGUFWeightReplaceType replaceType) {
        WeightImportGGUFTensor(weight, tensor, fileName, offset, replaceType, 1.f);
    }

    void WeightImportGGUFTensor(Data* weight, ggml_tensor *tensor, std::string &fileName, uint64_t offset,
                                GGUFWeightReplaceRule::GGUFWeightReplaceType replaceType, float tensorScale) {
        if (tensor->type == GGML_TYPE_NVFP4) {
            ImportGGUFNVFP4(*weight, *tensor, fileName, offset, replaceType, tensorScale);
            return;
        }
        if (tensor->type == GGML_TYPE_MXFP4) {
            AssertInFastLLM(replaceType == GGUFWeightReplaceRule::GGUFWeightReplaceDirect &&
                            tensor->dims.size() == 2 && tensor->dims[1] % 32 == 0,
                            "MXFP4 GGUF import requires a block-aligned matrix.");
            weight->dataType = DataType::NVFP4;
            weight->blockK = 1;
            weight->blockM = 32;
            weight->Resize(tensor->dims);
            weight->UpdateUnitSize();
            weight->Allocate();
            const size_t blocks = (size_t)tensor->dims[0] * tensor->dims[1] / 32;
            auto *scales = GetNVFP4ScaleData(*weight);
            AssertInFastLLM(scales != nullptr, "MXFP4 GGUF compact allocation failed.");
            std::vector<uint8_t> source(blocks * 17);
            ReadGGUFTensorBytes(fileName, offset, source.data(), source.size());
            for (size_t b = 0; b < blocks; ++b) {
                const uint8_t *src = source.data() + b * 17;
                uint8_t *dst = weight->cpuData + b * 16;
                scales[b] = src[0];
                PackGGUFFP4Group(src + 1, dst, 8);
            }
            return;
        }
        // Keep the source-format marker even when a GGUF tensor is imported as
        // a plain floating-point Data object.  Some architectures need to
        // distinguish GGUF's canonicalized parameters from their native
        // checkpoint representation (for example Qwen3.5 RMSNorm offsets).
        weight->isGGUFData = true;
        if (tensor->type == ggml_type::GGML_TYPE_F32) {
            weight->dataType = DataType::FLOAT32;    
        } else if (tensor->type == ggml_type::GGML_TYPE_F16) {
            weight->dataType = DataType::FLOAT16;
        } else if (tensor->type == GGML_TYPE_BF16 && tensor->name == "token_embd.weight") {
            weight->dataType = DataType::BFLOAT16;
        } else {
            weight->dataType = DataType::DATA_GGUF_FORMAT;
        }

        if (replaceType == GGUFWeightReplaceRule::GGUFWeightReplacePlanarQ8) {
            AssertInFastLLM(tensor->type == GGML_TYPE_Q8_0 && tensor->dims.size() == 2,
                            "Planar Q8 import requires a Q8_0 matrix.");
            weight->ggmlType = GGML_TYPE_Q8_0;
            weight->Resize(tensor->dims);
            weight->Allocate(false);
            const size_t rows = tensor->dims[0], cols = tensor->dims[1], blocks = cols / 32;
            const size_t scaleStride = (blocks + 7) & ~size_t(7);
            std::vector<uint8_t> source(rows * (cols + scaleStride * 2));
            ReadGGUFTensorBytes(fileName, offset, source.data(), source.size());
            const auto *scales = source.data() + rows * cols;
            for (size_t row = 0; row < rows; ++row) {
                for (size_t g = 0; g < blocks; ++g) {
                    const auto b = row * blocks + g;
                    uint8_t *dst = weight->cpuData + b * sizeof(block_q8_0);
                    std::memcpy(dst, scales + 2 * (row * scaleStride + g), 2);
                    std::memcpy(dst + 2, source.data() + b * 32, 32);
                }
            }
            weight->forceGGUFFp32Dequant = true;
        } else if (replaceType == GGUFWeightReplaceRule::GGUFWeightReplaceDirect) {
            if (weight->dataType != DataType::DATA_GGUF_FORMAT) {
                weight->Resize(tensor->dims);
                weight->Allocate();
            } else {
                weight->dims = tensor->dims;
                weight->ggmlTensor = (void*)(new ggml_tensor());
                weight->ggmlType = tensor->type;

                weight->expansionBytes = ggml_nbytes(tensor);
                weight->cpuData = new uint8_t[ggml_nbytes(tensor)];
                (*(ggml_tensor*)weight->ggmlTensor) = *tensor;
            }

            ReadGGUFTensorBytes(fileName, offset, weight->cpuData, ggml_nbytes(tensor));
        } else if (replaceType == GGUFWeightReplaceRule::GGUFWeightReplaceForceFP32 ||
                   replaceType == GGUFWeightReplaceRule::GGUFWeightReplaceForceFP16 ||
                   replaceType == GGUFWeightReplaceRule::GGUFWeightReplaceForceBF16) {
            const bool fp32 = replaceType == GGUFWeightReplaceRule::GGUFWeightReplaceForceFP32;
            const bool bf16 = replaceType == GGUFWeightReplaceRule::GGUFWeightReplaceForceBF16;
            weight->dataType = fp32 ? DataType::FLOAT32 : bf16 ? DataType::BFLOAT16 : DataType::FLOAT16;
            weight->Resize(tensor->dims);
            weight->Allocate();

            const size_t bytes = ggml_nbytes(tensor);
            std::vector<uint8_t> original(bytes);
            ReadGGUFTensorBytes(fileName, offset, original.data(), bytes);

            const auto toFloat = ggml_type_to_float(tensor->type);
            AssertInFastLLM(tensor->type == GGML_TYPE_F32 || toFloat != nullptr,
                "WeightImportGGUFTensor: weight " + tensor->name + "(type " +
                ggml_type_name(tensor->type) + ") can't convert to fp32.");
            std::vector<float> floatData(fp32 ? 0 : weight->Count(0));
            float *destination = fp32 ? reinterpret_cast<float *>(weight->cpuData) : floatData.data();
            if (tensor->type == GGML_TYPE_F32) {
                std::memcpy(destination, original.data(), bytes);
            } else {
                toFloat(original.data(), destination, weight->Count(0));
            }
            if (bf16) {
                for (int i = 0; i < weight->Count(0); ++i)
                    reinterpret_cast<uint16_t *>(weight->cpuData)[i] = Float32ToBFloat16RNEBits(destination[i]);
            } else if (!fp32) {
                Float32ToFloat16(destination, reinterpret_cast<uint16_t *>(weight->cpuData), weight->Count(0));
            }
        } else {
            ErrorInFastLLM("WeightImportGGUFTensor: Unsupport replace type.");
        }
    }

    static json11::Json ReadGGUFScalar(GGUFBuffer &buffer, int type) {
        switch (type) {
            case GGUF_TYPE_UINT8:
                return (int)buffer.Read<uint8_t>();
            case GGUF_TYPE_INT8:
                return (int)buffer.Read<int8_t>();
            case GGUF_TYPE_UINT16:
                return (int)buffer.Read<uint16_t>();
            case GGUF_TYPE_INT16:
                return (int)buffer.Read<int16_t>();
            case GGUF_TYPE_UINT32:
                return (long long)buffer.Read<uint32_t>();
            case GGUF_TYPE_INT32:
                return (int)buffer.Read<int32_t>();
            case GGUF_TYPE_FLOAT32:
                return (double)buffer.Read<float>();
            case GGUF_TYPE_BOOL:
                return buffer.ReadBool();
            case GGUF_TYPE_STRING:
                return buffer.ReadString();
            case GGUF_TYPE_UINT64: {
                uint64_t value = buffer.Read<uint64_t>();
                if (value <= (uint64_t)std::numeric_limits<long long>::max()) {
                    return (long long)value;
                }
                // json11 has no unsigned 64-bit representation. A double is
                // still preferable to rejecting otherwise valid metadata.
                return (double)value;
            }
            case GGUF_TYPE_INT64:
                return (long long)buffer.Read<int64_t>();
            case GGUF_TYPE_FLOAT64:
                return buffer.Read<double>();
            default:
                ErrorInFastLLM("Unsupported GGUF metadata scalar type " +
                               std::to_string(type) + ".\n");
                return json11::Json();
        }
    }

    static json11::Json ReadGGUFValue(GGUFBuffer &buffer, int type) {
        if (type != GGUF_TYPE_ARRAY) {
            return ReadGGUFScalar(buffer, type);
        }

        int elementType = buffer.Read<int32_t>();
        uint64_t count = buffer.Read<uint64_t>();
        AssertInFastLLM(elementType != GGUF_TYPE_ARRAY,
                        "Nested GGUF metadata arrays are not supported.\n");
        json11::Json::array values;
        values.reserve((size_t)count);
        for (uint64_t i = 0; i < count; i++) {
            values.emplace_back(ReadGGUFScalar(buffer, elementType));
        }
        return values;
    }

    static void SkipGGUFScalar(GGUFBuffer &buffer, int type) {
        switch (type) {
            case GGUF_TYPE_UINT8:   (void)buffer.Read<uint8_t>();  break;
            case GGUF_TYPE_INT8:    (void)buffer.Read<int8_t>();   break;
            case GGUF_TYPE_UINT16:  (void)buffer.Read<uint16_t>(); break;
            case GGUF_TYPE_INT16:   (void)buffer.Read<int16_t>();  break;
            case GGUF_TYPE_UINT32:  (void)buffer.Read<uint32_t>(); break;
            case GGUF_TYPE_INT32:   (void)buffer.Read<int32_t>();  break;
            case GGUF_TYPE_FLOAT32: (void)buffer.Read<float>();    break;
            case GGUF_TYPE_BOOL:    (void)buffer.ReadBool();       break;
            case GGUF_TYPE_STRING:  (void)buffer.ReadString();     break;
            case GGUF_TYPE_UINT64:  (void)buffer.Read<uint64_t>(); break;
            case GGUF_TYPE_INT64:   (void)buffer.Read<int64_t>();  break;
            case GGUF_TYPE_FLOAT64: (void)buffer.Read<double>();   break;
            default:
                ErrorInFastLLM("Unsupported GGUF metadata scalar type " +
                               std::to_string(type) + ".\n");
        }
    }

    static void SkipGGUFValue(GGUFBuffer &buffer, int type) {
        if (type != GGUF_TYPE_ARRAY) {
            SkipGGUFScalar(buffer, type);
            return;
        }
        int elementType = buffer.Read<int32_t>();
        uint64_t count = buffer.Read<uint64_t>();
        AssertInFastLLM(elementType != GGUF_TYPE_ARRAY,
                        "Nested GGUF metadata arrays are not supported.\n");
        for (uint64_t i = 0; i < count; i++) {
            SkipGGUFScalar(buffer, elementType);
        }
    }

    void ReadGGUFMetaData(const std::string &fileName, json11::Json &config) {
        int ggufAlignment = GGUF_DEFAULT_ALIGNMENT;
        GGUFBuffer ggufBuffer = GGUFBuffer(fileName);
        int magic = ggufBuffer.Read<int> ();
        int version = ggufBuffer.Read<int> ();
        uint64_t tensorCount = ggufBuffer.Read <uint64_t> ();
        uint64_t metaDataCount = ggufBuffer.Read <uint64_t> ();

        json11::Json::object jsonConfig;
        jsonConfig["magic"] = magic;
        jsonConfig["version"] = version;
        jsonConfig["tensorCount"] = (int)tensorCount;
        jsonConfig["metaDataCount"] = (int)metaDataCount;

        json11::Json::object paramsConfig;

        for (int i = 0; i < metaDataCount; i++) {
            std::string key = ggufBuffer.ReadString();
            // printf("key = %s\n", key.c_str());
            int type = ggufBuffer.Read<int32_t>();
            paramsConfig[key] = ReadGGUFValue(ggufBuffer, type);
        }

        jsonConfig["params"] = paramsConfig;
        config = json11::Json(jsonConfig);
    }

    void AppendGGUFTasks(std::string arch, const std::string &fileName, std::vector <ReadGGUFTask> &tasks) {
        int ggufAlignment = GGUF_DEFAULT_ALIGNMENT;
        GGUFBuffer ggufBuffer = GGUFBuffer(fileName);
        int magic = ggufBuffer.Read<int> ();
        int version = ggufBuffer.Read<int> ();
        uint64_t tensorCount = ggufBuffer.Read <uint64_t> ();
        uint64_t metaDataCount = ggufBuffer.Read <uint64_t> ();

        for (int i = 0; i < metaDataCount; i++) {
            std::string key = ggufBuffer.ReadString();
            int type = ggufBuffer.Read<int32_t>();
            SkipGGUFValue(ggufBuffer, type);
        }

        std::vector <std::pair <ggml_tensor, uint64_t> > tensors; // <tensors, offset>
        tensors.resize(tensorCount);

        for (int i = 0; i < tensorCount; i++) {
            std::string tensorName = ggufBuffer.ReadString();
            uint32_t ndims = ggufBuffer.Read <uint32_t> ();
        
            for (int j = 0; j < ndims; j++) {
                int64_t dim = ggufBuffer.Read <int64_t> ();
                tensors[i].first.dims.push_back(dim);
            }

            for (int j = 0; j < GGML_MAX_DIMS; j++) {
                tensors[i].first.ne[j] = 1;
                if (j < ndims) {
                    tensors[i].first.ne[j] = tensors[i].first.dims[j];
                }
            }

            std::reverse(tensors[i].first.dims.begin(), tensors[i].first.dims.end());

            int type = ggufBuffer.Read <int> ();
            uint64_t offset = ggufBuffer.Read <uint64_t> ();
            // HY4 assigns wire type 43 to scalar E4M3, while the native schema
            // assigns it to block-scaled MXFP8. Keep this byte view local to HY4.
            if (arch == "hy_v4_flash") {
                const bool engram = tensorName == "per_layer_token_embd.weight";
                if (type == 43 && engram)
                    type = GGML_TYPE_I8;
                else if (type == 43 || (engram && type != GGML_TYPE_BF16))
                    throw std::runtime_error("Unsupported HY4 GGUF tensor type " + std::to_string(type) +
                                             " for " + tensorName + " in " + fileName);
            }

            {
                const auto traits = type >= 0 && type < GGML_TYPE_COUNT
                    ? type_traits.find(static_cast<ggml_type>(type)) : type_traits.end();
                if (traits == type_traits.end() || !traits->second.type_size || traits->second.blck_size <= 0 ||
                    (type == GGML_TYPE_NVFP4 && arch != "inkling2_loop" && arch != "qwen3_5" && arch != "qwen35"))
                    throw std::runtime_error("Unsupported GGUF tensor type " + std::to_string(type) +
                                             " for " + tensorName + " in " + fileName);
                tensors[i].first.type = traits->first;
                const size_t type_size = traits->second.type_size;
                const int64_t blck_size = traits->second.blck_size;

                // calculate byte offsets given the tensor shape and type
                tensors[i].first.nb[0] = type_size;
                tensors[i].first.nb[1] = tensors[i].first.nb[0] * (tensors[i].first.ne[0] / blck_size);
                for (int j = 2; j < GGML_MAX_DIMS; ++j) {
                    tensors[i].first.nb[j] = tensors[i].first.nb[j - 1] * tensors[i].first.ne[j - 1];
                }
            }

            tensors[i].first.name = tensorName;
            tensors[i].second = offset;
        }

        // we require the data section to be aligned, so take into account any padding
        if (fseek(ggufBuffer.f, GGML_PAD(ftell(ggufBuffer.f), ggufAlignment), SEEK_SET) != 0) {
            printf("alignment error\n");
            exit(0);
        }

        uint64_t baseOffset = ftell(ggufBuffer.f);
        uint64_t curPos = baseOffset;

        if (arch == "hy_v4_flash" || arch == "inkling2_loop" || arch == "muse_glimmer_mmproj") {
            const auto end = std::ifstream(fileName, std::ios::binary | std::ios::ate).tellg();
            AssertInFastLLM(end >= 0, "Cannot read GGUF shard size: " + fileName);
            const uint64_t size = static_cast<uint64_t>(end);
            for (auto &item : tensors) {
                AssertInFastLLM(baseOffset <= size && item.second <= size - baseOffset &&
                                ggml_nbytes(&item.first) <= size - baseOffset - item.second,
                                "Invalid GGUF tensor range: " + item.first.name);
                tasks.emplace_back(item.first.name, nullptr, item.first, fileName, baseOffset + item.second);
            }
            return;
        }
        for (auto &item : tensors) {
            if (curPos != baseOffset + item.second) {
                ErrorInFastLLM("read weight " + item.first.name + " error.\n");
            }
            item.second = curPos;
            curPos += GGML_PAD(ggml_nbytes(&item.first), ggufAlignment);
        }
        AppendGGUFTensorTasks(arch, fileName, tensors, tasks);
    }

    // Keep the table in its source representation. Embedding converts only the
    // rows requested by the caller, independently of the activation precision.
    static GGUFWeightReplaceRule::GGUFWeightReplaceType ResolveGGUFImportRule(
            const std::string &arch, const ggml_tensor &tensor,
            GGUFWeightReplaceRule::GGUFWeightReplaceType rule) {
        using Rule = GGUFWeightReplaceRule;
        if (tensor.name != "token_embd.weight" || tensor.dims.size() != 2) return rule;
        if (tensor.type == GGML_TYPE_F16 || tensor.type == GGML_TYPE_BF16 || tensor.type == GGML_TYPE_F32) {
            return rule == Rule::GGUFWeightReplaceForceFP32 ? Rule::GGUFWeightReplaceDirect : rule;
        }
        const bool packedHost = arch == "qwen4_exp" || arch == "glm5_next" || arch == "deepseek_v41";
        const bool packedCuda = arch == "qwen4_exp" && GGUFSupportsCudaEmbedding(tensor.type);
        if (packedHost && (GetLowMemMode() || !GetCudaEmbedding() || packedCuda) &&
            GGUFSupportsHostEmbedding(tensor.type, tensor.dims[1])) {
            return Rule::GGUFWeightReplaceDirect;
        }
        return rule;
    }

    void AppendGGUFTensorTasks(const std::string &arch, const std::string &fileName,
                               const std::vector<std::pair<ggml_tensor, uint64_t>> &tensors,
                               std::vector<ReadGGUFTask> &tasks) {
        const auto weightNameConverterRules = GetGGUFWeightReplaceRules(arch);
        for (const auto &[tensor, offset] : tensors) {
            std::string name = tensor.name;
            bool matched = false;

            for (auto &it : weightNameConverterRules) {
                if (std::regex_search(name, it.pattern)) {
                    matched = true;

                    if (it.type == GGUFWeightReplaceRule::GGUFWeightReplaceDirect ||
                        it.type == GGUFWeightReplaceRule::GGUFWeightReplaceTensorScale) {
                        name = std::regex_replace(name, it.pattern, it.names[0]);
                        if (name == "ignore") {
                            break;
                        }
                        tasks.emplace_back(name, nullptr, tensor, fileName,
                                           offset, it.type);
                        // A sidecar now names its matrix. Do not match that name again as a weight.
                        if (it.type == GGUFWeightReplaceRule::GGUFWeightReplaceTensorScale) break;
                    } else if (it.type == GGUFWeightReplaceRule::GGUFWeightReplaceForceFP32 ||
                                it.type == GGUFWeightReplaceRule::GGUFWeightReplaceForceFP16 ||
                                it.type == GGUFWeightReplaceRule::GGUFWeightReplaceForceBF16) {
                        name = std::regex_replace(name, it.pattern, it.names[0]);
                        if (name == "ignore") {
                            break;
                        }
                        tasks.push_back (
                            ReadGGUFTask (
                                name, nullptr, tensor, fileName, offset,
                                ResolveGGUFImportRule(arch, tensor, it.type)
                            )
                        );
                    } else if (it.type == GGUFWeightReplaceRule::GGUFWeightReplacePacked) {
                        std::string prefix = std::regex_replace(name, it.pattern, it.names[0]);
                        std::string suffix = std::regex_replace(name, it.pattern, it.names[1]);

                        int packedBatch = tensor.ne[2];
                        ggml_tensor singleTensor = tensor;
                        singleTensor.dims.erase(singleTensor.dims.begin());
                        singleTensor.ne[2] = 1;
                        singleTensor.nb[2] = singleTensor.nb[3] = singleTensor.nb[1];

                        for (int idx = 0; idx < packedBatch; idx++) {
                            std::string modelName = prefix + std::to_string(idx) + suffix;
                            tasks.push_back (
                                ReadGGUFTask (
                                    modelName, nullptr, singleTensor, 
                                    fileName, offset + idx * ggml_nbytes(&singleTensor)
                                )
                            );
                        }
                    }
                }
            } 

            if (!matched) {
                printf("unmatched weight %s (", name.c_str());
                for (auto it : tensor.dims) {
                    printf("%d ", it);
                }
                printf(") type = %s\n", ggml_type_name(tensor.type));
            }
        }
    }

    void ReadGGUF(basellm *model, const std::string &fileName, std::vector <ReadGGUFTask> &tasks) {
        // 仅做测试用
        int ggufAlignment = GGUF_DEFAULT_ALIGNMENT;
        GGUFBuffer ggufBuffer = GGUFBuffer(fileName);
        int magic = ggufBuffer.Read<int> ();
        int version = ggufBuffer.Read<int> ();
        uint64_t tensorCount = ggufBuffer.Read <uint64_t> ();
        uint64_t metaDataCount = ggufBuffer.Read <uint64_t> ();

        printf("magic = %d\n", magic);
        printf("version = %d\n", version);
        printf("tensorCount = %d\n", (int)tensorCount);
        printf("metaDataCount = %d\n", (int)metaDataCount);

        for (int i = 0; i < metaDataCount; i++) {
            std::string key = ggufBuffer.ReadString();
            printf("key = %s\n", key.c_str());
            int type = ggufBuffer.Read<int32_t>();
            if (type == GGUF_TYPE_ARRAY) {
                SkipGGUFValue(ggufBuffer, type);
                printf("value = <array>\n");
            } else {
                printf("value = %s\n",
                       ReadGGUFScalar(ggufBuffer, type).dump().c_str());
            }
        }

        std::vector <std::pair <ggml_tensor, uint64_t> > tensors; // <tensors, offset>
        tensors.resize(tensorCount);

        for (int i = 0; i < tensorCount; i++) {
            std::string tensorName = ggufBuffer.ReadString();
            uint32_t ndims = ggufBuffer.Read <uint32_t> ();
        
            for (int j = 0; j < ndims; j++) {
                int64_t dim = ggufBuffer.Read <int64_t> ();
                tensors[i].first.dims.push_back(dim);
            }

            for (int j = 0; j < GGML_MAX_DIMS; j++) {
                tensors[i].first.ne[j] = 1;
                if (j < ndims) {
                    tensors[i].first.ne[j] = tensors[i].first.dims[j];
                }
            }

            std::reverse(tensors[i].first.dims.begin(), tensors[i].first.dims.end());

            int type = ggufBuffer.Read <int> ();
            uint64_t offset = ggufBuffer.Read <uint64_t> ();

            {
                tensors[i].first.type = (ggml_type)type;
                // check that tensor type is within defined range
                /* if (tensors[i].first.type < 0 || tensors[i].first.type >= GGML_TYPE_COUNT) {
                    GGML_LOG_ERROR("%s: tensor '%s' has invalid ggml type %d (%s)\n",
                        __func__, tensors[i].first.name, tensors[i].first.type, ggml_type_name(tensors[i].first.type));
                    ok = false;
                    break;
                }*/ 
                const size_t  type_size = ggml_type_size(tensors[i].first.type);
                const int64_t blck_size = ggml_blck_size(tensors[i].first.type);

                // check that row size is divisible by block size
                /*if (blck_size == 0 || tensors[i].first.ne[0] % blck_size != 0) {
                    GGML_LOG_ERROR("%s: tensor '%s' of type %d (%s) has %" PRId64 " elements per row, "
                        "not a multiple of block size (%" PRId64 ")\n",
                        __func__, tensors[i].first.name, (int) tensors[i].first.type, ggml_type_name(tensors[i].first.type), tensors[i].first.ne[0], blck_size);
                    ok = false;
                    break;
                }*/

                // calculate byte offsets given the tensor shape and type
                tensors[i].first.nb[0] = type_size;
                tensors[i].first.nb[1] = tensors[i].first.nb[0] * (tensors[i].first.ne[0] / blck_size);
                for (int j = 2; j < GGML_MAX_DIMS; ++j) {
                    tensors[i].first.nb[j] = tensors[i].first.nb[j - 1] * tensors[i].first.ne[j - 1];
                }
            }

            tensors[i].first.name = tensorName;
            tensors[i].second = offset;
        }

        // we require the data section to be aligned, so take into account any padding
        if (fseek(ggufBuffer.f, GGML_PAD(ftell(ggufBuffer.f), ggufAlignment), SEEK_SET) != 0) {
            printf("alignment error\n");
            exit(0);
        }

        uint64_t baseOffset = ftell(ggufBuffer.f);

        uint64_t curPos = baseOffset;

        std::vector <GGUFWeightReplaceRule> weightNameConverterRules = GetGGUFWeightReplaceRules(model->model_type);
        for (int i = 0; i < tensorCount; i++) {
            if (curPos != baseOffset + tensors[i].second) {
                ErrorInFastLLM("read weight " + tensors[i].first.name + " error.\n");
                exit(0);
            } 

            std::string name = tensors[i].first.name;
            bool matched = false;

            for (auto &it : weightNameConverterRules) {
                if (std::regex_search(name, it.pattern)) {
                    matched = true;

                    if (it.type == GGUFWeightReplaceRule::GGUFWeightReplaceDirect) {
                        name = std::regex_replace(name, it.pattern, it.names[0]);
                        if (model->weight.weight.find(name) != model->weight.weight.end()) {
                            tasks.push_back (
                                ReadGGUFTask (
                                    name, &model->weight.weight[name], tensors[i].first, ggufBuffer.fileName, baseOffset + tensors[i].second
                                )
                            );
                            // printf("replace %s\n", name.c_str());
                        }
                    } else if (it.type == GGUFWeightReplaceRule::GGUFWeightReplaceForceFP32) {
                        name = std::regex_replace(name, it.pattern, it.names[0]);
                        if (model->weight.weight.find(name) != model->weight.weight.end()) {
                            tasks.push_back (
                                ReadGGUFTask (
                                    name, &model->weight.weight[name], tensors[i].first, ggufBuffer.fileName, baseOffset + tensors[i].second, 
                                    ResolveGGUFImportRule(model->model_type, tensors[i].first, it.type)
                                )
                            );
                            // printf("replace %s\n", name.c_str());
                        }
                    } else if (it.type == GGUFWeightReplaceRule::GGUFWeightReplacePacked) {
                        std::string prefix = std::regex_replace(name, it.pattern, it.names[0]);
                        std::string suffix = std::regex_replace(name, it.pattern, it.names[1]);

                        int packedBatch = tensors[i].first.ne[2];
                        ggml_tensor singleTensor = tensors[i].first;
                        singleTensor.dims.erase(singleTensor.dims.begin());
                        singleTensor.ne[2] = 1;
                        singleTensor.nb[2] = singleTensor.nb[3] = singleTensor.nb[1];

                        for (int idx = 0; idx < packedBatch; idx++) {
                            std::string modelName = prefix + std::to_string(idx) + suffix;
                            if (model->weight.weight.find(modelName) != model->weight.weight.end()) {
                                tasks.push_back (
                                    ReadGGUFTask (
                                        modelName, &model->weight.weight[modelName], singleTensor, 
                                        ggufBuffer.fileName, baseOffset + tensors[i].second + idx * ggml_nbytes(&singleTensor)
                                    )
                                );
                            }
                        }
/*
                        printf("name = %s\n", name.c_str());
                        printf("prefix = %s\n", prefix.c_str());
                        printf("suffix = %s\n", suffix.c_str());
                        printf("nbytes = %d\n", ggml_nbytes(&tensors[i].first));

                        for (int j = 0; j < GGML_MAX_DIMS; j++) {
                            printf("i = %d, ne = %d\n", j, tensors[i].first.ne[j]);
                        }
*/
                    }
                }
            } 

            if (!matched) {
                printf("unmatched weight %s (", name.c_str());
                for (auto it : tensors[i].first.dims) {
                    printf("%d ", it);
                }
                printf(") type = %s\n", ggml_type_name(tensors[i].first.type));
            }

            curPos += GGML_PAD(ggml_nbytes(&tensors[i].first), ggufAlignment);
        }
        
        // exit(0);
    }
}
