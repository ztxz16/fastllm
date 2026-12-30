#pragma once
#include "fastllm.h"

bool FastllmCudaInt8PerChannelLinear(const fastllm::Data &input, const fastllm::Data &weight,
                                    const fastllm::Data &bias, fastllm::Data &output);
