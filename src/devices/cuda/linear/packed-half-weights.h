#pragma once

namespace fastllm { class Data; }
void FastllmCudaReleasePackedHalfWeights(const fastllm::Data *weight);

// Load-time only. All component weights must have exclusive device storage.
bool FastllmCudaCoalesceHalfWeights(fastllm::Data *const *weights, int count);
