#pragma once
#include <cstdint>
#include "fastllm-native-prefill-policy.cuh"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
namespace fastllm_native_prefill {
bool Supported(int bits);
// Full FP32 prefill using an already reserved native arena. Unsupported devices,
// layouts, capture or missing arena retain the caller's original GEMM.
bool Fp32(const float *input, const float *weight, float *output, int m, int n, int k,
          void *arena = nullptr, size_t arenaBytes = 0);
// Optional W8A8 / W4A4 prefill. These paths change activation precision;
// unsupported shapes, graph capture and unavailable cuBLAS plans return false.
// Modes: 0=Linear, 1=Linear+SwiGLU, 2=Linear+residual. Failures after output
// writes throw instead of falling back and applying residual a second time.
bool Fp8(const half *input, const uint8_t *weight, const float *scales, const half *bias, half *output, int m,
         int n, int k, int mode = 0);
// E4M3 operands have one FP32 scale per input row and output channel.
bool Fp8ScaledHalfSm120(const uint8_t *input, const uint8_t *weight, const float *xs, const float *ws,
                        half *output, int m, int n, int k, int device, int sms, cudaStream_t stream);
bool Fp8ScaledLogitsSm120(const uint8_t *input, const uint8_t *weight, const float *xs, const float *ws,
                          float *logits, int m, int n, int k, int device, int sms, cudaStream_t stream);
size_t Fp8DraftPacketBytes(int m, int n, int k);
void PackFp8DraftInput(const __nv_bfloat16 *input, void *packet, int m, int k);
bool Fp8DraftScoresFromPacket(const void *packet, const uint8_t *weight, const float *scales, half *out,
                              int m, int n, int k);
bool Fp8DraftScores(const __nv_bfloat16 *input, const uint8_t *weight, const float *scales, half *out,
                    int m, int n, int k, void *scratch, size_t bytes);
size_t Fp8VerifyScratchBytes(int m, int n, int k, bool draft = false);
bool Fp8VerifyLogits(const half *input, const uint8_t *weight, const float *scales, float *logits,
                     int m, int n, int k, void *scratch, size_t bytes);
// Packed per-output-channel E4M3 weights; FP32 bias and BF16 output.
bool Fp8BFloat16(const __nv_bfloat16 *input, const uint8_t *weight, const float *bias,
                __nv_bfloat16 *output, int m, int n, int k);
// Same activation quantization with contiguous E4M3 weights and separate row scales.
bool Fp8BFloat16(const __nv_bfloat16 *input, const uint8_t *weight, const float *bias,
                __nv_bfloat16 *output, int m, int n, int k, const float *rowScales);
// Row-major NVFP4 groups with a separate FP32 multiplier in each row header.
// The direct MMA path keeps FP16 activations and can be graph-captured.
// Fp4Compact modes match Fp4: plain, SwiGLU, or a residual add.
inline bool CompactDecodeShape(int n, int k) {
    return k >= 2048 && k % 64 == 0 && n >= k;
}
inline bool CompactSmallBatchShape(int m, int n, int k) {
    return m > 1 && m < 128 && n >= 16 && n % 16 == 0 && k >= 64 && k % 64 == 0;
}
bool CanProjectAfterNorm(const half *normalized, const uint8_t *weight, const half *output,
                         int rows, int columns, int width);
// The preceding RMSNorm must signal the dependent grid on this stream.
void ProjectAfterNorm(const half *normalized, const uint8_t *weight, half *output,
                      int rows, int columns, int width);
bool Fp4CompactSwiGLU(const half *input, const uint8_t *weight, half *output, int n, int k);
bool Fp4CompactAdd(const half *input, const uint8_t *weight, half *output, int n, int k,
                   int keyHeads, int valueHeads, int headDim, int rows = 1);
bool Fp4Compact(const half *input, const uint8_t *weight, const half *bias, half *output,
                int m, int n, int k, int mode = 0);
bool Fp4(const half *input, const uint32_t *weight, const uint8_t *scales, const float *global,
         const half *bias, half *output, int m, int n, int packedN, int k, int mode = 0, bool nativeLayout = false);
bool Fp4(const half *input, const uint32_t *weight, const uint8_t *scales, const float *global,
         const half *bias, half *output, int m, int n, int packedN, int k, int mode, bool nativeLayout,
         bool correctActivation);
} // namespace fastllm_native_prefill
