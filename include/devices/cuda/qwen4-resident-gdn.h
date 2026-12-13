#pragma once
#include "fastllm.h"

namespace fastllm {
bool CanUseResidentGdnPrompt(const Data &qkv, int keyHeads, int valueHeads,
                          int keyDim, int valueDim, int tokens);
bool TryResidentGdnPrompt(const Data &qkv, const Data &conv, Data &history, const Data &decay,
                       const Data &beta, const Data &z, const Data &norm, Data &state,
                       Data &output, int tokens, float eps, bool tiledOutput,
                       Data *fusedOutProjWeight = nullptr, Data *fusedOutProjOut = nullptr,
                       bool *fusedOutProjDone = nullptr);
}
