#pragma once
#include "fastllm.h"

namespace fastllm::qwen4 {
bool TrySm120Fp8SharedExpert(const Data &activation, const Data &gateUp, const Data &down,
                             const Data &gate, Data &scalarOut, Data &out, bool fuseGateToF32);
bool TrySm120Fp8GdnProjAb(const Data &input, const Data &betaWeight, const Data &alphaWeight,
                          Data &betaOut, Data &alphaOut,
                          const Data *aLog = nullptr, const Data *dtBias = nullptr,
                          bool *fusedGatesDone = nullptr);
}
