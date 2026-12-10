#pragma once
#include "fastllm.h"

namespace fastllm {
size_t HostExpertPinBudget(const char *luid, unsigned nodeMask, size_t &pageSize);
bool HostExpertPinHeadroom();
bool HostNVFP4DecodeSupported(DataType activation);
void HostNVFP4DecodeRows(const Data &weight, const float *input, float *output,
                         int first, int last, bool gate, DataType activation,
                         const uint8_t *payload = nullptr);
}
