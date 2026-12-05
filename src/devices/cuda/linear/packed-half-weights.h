#pragma once

namespace fastllm { class Data; }
void FastllmCudaReleasePackedHalfWeights(const fastllm::Data *weight);
