#pragma once
#include "fastllm.h"

namespace fastllm::qwen4 {
bool CanUseSm89HcPrefill(int rows, int fullWidth, int groups, int device);
bool TrySm89HcPrefill(const Data &input, const Data *block, const Data *previous,
                      const Data &norm, const Data &down, const Data &up, const Data *inject,
                      int groups, float eps, Data &residual, Data &mixed, Data *injection,
                      Data *mixedHalf = nullptr);
} // namespace fastllm::qwen4
