#pragma once
#include "devices/cuda/naive-n05-kv.cuh"
#include "devices/cuda/naive-n05-dsa.h"

// Hopper prefill scoring for sixteen E4M3-rounded Q heads and unchanged K.
// No global scratch beyond the caller's existing score matrix.
namespace naive_indexer {
// False leaves outputs untouched; the caller retains its generic CUDA path.
bool Prepare();
void Launch(const __nv_bfloat16 *q, FastllmNaiveKV keys, const float *scales,
            const __nv_bfloat16 *weights, float *scores,
            int queries, int keyCount, int past, int stride);

// Native Hopper FP8 prefill. Call only for explicitly enabled FP8 compute.
struct FP8Entry {
    FastllmNaiveKV key;
    const __nv_bfloat16 *q, *weights;
    const float *scales;
    float *scores;
    int rows, keys, past, stride, part = 0, gap = 0;
};
// Bitmask of entries dispatched; zero preserves the caller's original path.
// Keep staged local K alive across coarse scoring and candidate refinement.
unsigned LaunchFP8(const FP8Entry *entries, int count, fastllm::Data &scratch, FP8Entry *staged);
// Reuse consumed coarse-score rows for exact BF16 K expansion when it fits.
// Remaining score rows must not overlap this region; no allocation is made.
bool StageRefinementKeys(const FP8Entry &entry, int consumedRows);
// Rescore the selected candidate IDs with the original BF16 arithmetic.
void RefineFP8(const FP8Entry &entry, unsigned long long *candidates, const int *ends, int count,
              const __nv_bfloat16 *expanded);

// Native Hopper SM90a WGMMA (m64n64k32) decode/verify FP8 indexer scoring.
struct WgmmaGroup {
    FastllmNaiveKV key;
    const void *const *cache;
    int stride;
    const __nv_bfloat16 *query[8];
    const float *scale[8];
    unsigned *scores[8];
    const int *live[8];
    int sequence[8];
};
bool LaunchWgmmaScores(const WgmmaGroup *groups, int groupCount, int queries,
                       int scoreBlocks, const __nv_bfloat16 *weights);
}

// Hopper SM90a Flash-DSA FP8 decode/verify attention (supports Split-K for small batches).
int FastllmCudaSm90FlashDsaDecodeSplits(int numRows, int heads);
int FastllmCudaSm90FlashDsaDecodeBatchLimit();
bool FastllmCudaTrySm90FlashDsaDecodeFp8(const __nv_bfloat16 *query, const float *sink,
                                         const FastllmNaiveDSARow *rows, int numRows,
                                         int heads, int kvHeads, __nv_bfloat16 *output,
                                         float *splitScratch, int splits);

// Hopper SM90a on-the-fly 3-term BF16-split WGMMA exact FP32 Router + fused Top-8 selection.
size_t FastllmCudaSm90VerifyRouterPartialBytes(int rows);
bool FastllmCudaTrySm90VerifyRouter(const __nv_bfloat16 *input, const float *weight,
                                    const float *bias, float *partialScratch,
                                    int *indices, float *scores,
                                    int rows, bool normalize, float scale);
