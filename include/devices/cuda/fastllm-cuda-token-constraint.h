#ifndef FASTLLM_CUDA_TOKEN_CONSTRAINT_H
#define FASTLLM_CUDA_TOKEN_CONSTRAINT_H
#include "token_constraint.h"
#include <memory>

// Batch configuration runs outside capture. Finish the stream before using
// the synchronous prepare API again. Mask and advance are capture-safe.
// Null programs represent unrestricted rows. IDs are float because
// the embedding/sampling graph uses the exact integer range below 2^24.
std::shared_ptr<void> FastllmCudaCreateTokenConstraintBatch(int capacity, int steps);
// Reserve once per serving device before admitting private PD receives.
void FastllmCudaReserveTokenConstraintPrograms(void *batch);
// Warm an immutable grammar on the current device without changing any live row.
std::shared_ptr<void> FastllmCudaPreloadTokenConstraintProgram(
    const std::shared_ptr<const fastllm::TokenConstraintProgram> &program);
void FastllmCudaPrepareTokenConstraintBatch(void *batch,
    const std::vector<std::shared_ptr<const fastllm::TokenConstraintProgram>> &programs,
    const std::vector<int> &states, int vocab);
// Decode tickets own the pinned upload buffers until their sampler readback completes.
void FastllmCudaInitTokenConstraintUploads(void *batch);
void FastllmCudaUpdateTokenConstraintRows(void *batch, int slot,
    const std::vector<std::shared_ptr<const fastllm::TokenConstraintProgram>> &programs,
    const std::vector<int> &states, const std::vector<char> &retain, int vocab);
// Release program references displaced by this upload after its stream completes.
void FastllmCudaReleaseTokenConstraintUpload(void *batch, int slot);
void FastllmCudaTokenConstraintMask(void *batch, int step, uint32_t *mask);
// Snapshot the cursor after the accepted proposals and the emitted correction/bonus.
// Rows refer to the previous proposal layout; the destination is in live request order.
bool FastllmCudaStageAcceptedConstraintRows(void *batch, const std::vector<int> &sourceRows,
    const int *prefix, const int *output, int width);
bool FastllmCudaBindContinuedConstraints(void *batch,
    const std::vector<std::shared_ptr<const fastllm::TokenConstraintProgram>> &programs,
    const std::vector<int> &initialStates, const std::vector<int> &sourceRows, int vocab);
void FastllmCudaSealContinuedConstraints(void *batch);
// Invalid branches use a safe embedding ID until the final step reports -1.
void FastllmCudaTokenConstraintAdvance(void *batch, int step, float *tokens, bool finalStep = false);
void FastllmCudaTokenConstraintApply(void *batch, float *logits, int steps);
void FastllmCudaTokenConstraintApplySpan(void *batch, float *logits, int steps, int first, int rows);
// Continuous decode uses one private cursor per row, including captured
// padded batches. Invalid IDs remain visible to the host, but embeddings get 0.
void FastllmCudaTokenConstraintApplyRows(void *batch, float *logits, int rows);
void FastllmCudaTokenConstraintAdvanceInPlace(void *batch, int *tokens,
                                           float *embeddingTokens, int rows);

#endif
