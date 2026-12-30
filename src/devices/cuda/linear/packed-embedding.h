#pragma once
#include "fastllm.h"

void FastllmCudaCompactNvfp4Embedding(const fastllm::Data &input, const fastllm::Data &weight,
                                     fastllm::Data &output);
