#pragma once

#ifdef USE_CUDA
namespace fastllm {
class Data;
struct GenerationConfig;
struct LastTokensUnit;

// Samples complete FP32 vocabulary rows on the current GPU. The optional
// histories correspond to the first historyCount rows. Tokens return on host.
void SampleCudaLogitsRows(Data &logits, const GenerationConfig *configs, int rows,
                         const LastTokensUnit *histories, int historyCount, int *tokens);
}
#endif
