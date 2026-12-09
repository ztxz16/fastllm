#ifndef FASTLLM_CUDA_VISION_H
#define FASTLLM_CUDA_VISION_H
#include "fastllm.h"

// Dense, bias-free vision TP partial projection. Both operands use the
// same floating type; accumulation and output remain FP32 until reduction.
bool FastllmCudaVisionLinearFloat32(const fastllm::Data &input,
                                    const fastllm::Data &weight,
                                    fastllm::Data &output);
// Convert a reduced vision projection with the round-to-nearest-even mode
// used by native half GEMV and tensor-core GEMM outputs. Generic ToDataType
// intentionally truncates toward zero and is not equivalent to this epilogue.
bool FastllmCudaVisionFloat32ToHalf(const fastllm::Data &input,
                                  fastllm::Data &output);
#ifndef USE_ROCM
void FastllmCudaVisionPackPixels(fastllm::Data &rgb, fastllm::Data &pixels, int device,
                                 int frames, int gridH, int gridW, int patch, int time, int merge,
                                 const std::vector<float> &mean, const std::vector<float> &stddev);
void FastllmCudaVisionProjectionResidual(const fastllm::Data &partial, const fastllm::Data &bias,
                                         fastllm::Data &residual, bool mlp);
bool FastllmCudaVisionAddPosition(fastllm::Data &hidden, fastllm::Data &weight,
                                  int side, int h, int w, int merge);
// Bound Q/K/V staging by head-token pairs; each spatial frame still attends in full.
constexpr int FastllmVisionAttentionHeadRows = 65536;
// Rotate packed Q/K in two spatial axes and run full bidirectional attention.
bool FastllmCudaVisionAttention(fastllm::Data &qkv, fastllm::Data &positionH,
                                fastllm::Data &positionW, fastllm::Data &angles,
                                int frames, int heads, int dim, fastllm::Data &output);
#endif
#endif
