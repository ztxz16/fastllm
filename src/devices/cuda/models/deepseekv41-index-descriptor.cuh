#pragma once

#include <cuda_bf16.h>
#include <cstdint>

struct V41DecodeIndexDescriptor {
    const __nv_bfloat16 *query, *keys;
    const float *weights;
    float *scores, *blockScores;
    uint8_t *candidates;
    int32_t *output;
    int heads, count, width, position, blocks;
    bool writeCandidates, useCandidates;
    int *candidateBlocks = nullptr, *candidateCount = nullptr;
    int candidateBlockSize = 0;
    const uint8_t *packedKeys = nullptr;
    int keyMode = 0, keyRowBytes = 0, keyVectorUnpack = 0;
};
