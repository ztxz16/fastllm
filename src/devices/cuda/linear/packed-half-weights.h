#pragma once

namespace fastllm { class Data; }
namespace fastllm::qwen4 { void ReleaseSm70DecodeTiles(const Data *weight); }
bool FastllmCudaIsTiledProjection(const fastllm::Data &weight);
void FastllmCudaReleaseTiledProjection(fastllm::Data &weight, bool restore);

// Return false for canonical weights. A null destination restores the owner
// in place before a move. Copies leave the source and its graph bindings intact.
bool FastllmCudaUnpackWeight(const fastllm::Data &weight, void *destination);
void FastllmCudaReleasePackedHalfWeights(const fastllm::Data *weight);

// Load-time only. All component weights must have exclusive device storage.
bool FastllmCudaCoalesceHalfWeights(fastllm::Data *const *weights, int count);
