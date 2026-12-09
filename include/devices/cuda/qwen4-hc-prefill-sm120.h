#pragma once
#include "fastllm.h"

namespace fastllm {
bool TrySm120HcNormalizedMix(const Data &input, const Data &down, const Data &up, int groups, Data &mixed);
bool CanUseSm120HcPrefill(int rows, int fullWidth, int hcCount, int device);
bool TrySm120HcPrefill(const Data &residualIn, const Data *block, const Data *prevInjection,
                       const Data &normWeight, const Data &downWeight,
                       const Data &upWeight, const Data *injectWeight,
                       int hcCount, float eps, Data &residualOut,
                       Data &mixedOut, Data *injectionOut,
                       Data *mixedHalfOut = nullptr);
}
