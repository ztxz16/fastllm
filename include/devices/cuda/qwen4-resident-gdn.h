#pragma once
#include "fastllm.h"

namespace fastllm {
bool TrySm120GdnPrompt(const Data &qkv, const Data &conv, Data &history, const Data &decay,
                       const Data &beta, const Data &z, const Data &norm, Data &state,
                       Data &output, int tokens, float eps, bool tiledOutput);
}
