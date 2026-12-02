#pragma once
#include "fastllm.h"
namespace fastllm {
bool FastllmCudaTryFp8DraftScores(const Data &input, Data &weight, const Data &bias, Data &scores);
// The packet contains row-quantized FP8 activations and their FP32 scales.
bool FastllmCudaTryPackFp8DraftInput(const Data &input, const Data &head, Data &packet);
bool FastllmCudaTryFp8DraftScoresFromPacket(const Data &packet, const std::vector<int> &inputShape,
                                           Data &weight, const Data &bias, Data &scores);
bool FastllmCudaTryFp8VerifyLogits(const Data &input, Data &weight, const Data &bias, Data &logits);
size_t FastllmCudaNativeFp8GraphScratchBytes(const Data &weight, int rows);
// Optional activation-quantized prefill, with complete Linear fallback.
bool FastllmCudaNativeFp8FusedCanRun(const Data &, const Data &, const Data &, const Data &, bool);
bool FastllmCudaNativeFp8Fused(Data &, Data &, Data &, bool);

bool FastllmCudaNativeNvfp4FusedCanRun(const Data &, const Data &, const Data &, const Data &, bool);
bool FastllmCudaNativeNvfp4Fused(Data &, Data &, Data &, bool);

bool FastllmCudaTryCompactNvfp4LinearAdd(const Data &, const Data &, const Data &, Data &,
                                        int keyHeads, int valueHeads, int headDim);
bool FastllmCudaTryCompactNvfp4NormLinear(const Data &input, const Data &normWeight, float eps,
                                         const Data &weight, const Data &bias, Data &normalized, Data &output);
bool FastllmCudaTryCompactNvfp4LinearSwiglu(const Data &, const Data &, const Data &, Data &);
bool FastllmCudaTryNativeNvfp4Linear(const Data &, Data &, const Data &, Data &, int, int, int);
bool FastllmCudaNativeNvfp4LayoutFusedCanRun(const Data &, const Data &, const Data &, const Data &, bool);
bool FastllmCudaNativeNvfp4LayoutFused(Data &, Data &, Data &, bool);
void FastllmCudaRestoreNativeNvfp4(Data &);
} // namespace fastllm
