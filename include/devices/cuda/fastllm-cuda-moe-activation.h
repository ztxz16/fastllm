#pragma once

#include "fastllm.h"

struct CUstream_st;

namespace fastllm {
void ResizeCudaMoeOutput(const Data &input, Data &output);

// Both projections and route reduction belong to MergeMOE. A model can
// supply the intermediate activation when it includes quantization and
// must consume route scores before the down projection.
struct CudaMoeActivation {
    virtual void Run(const Data &gateUp, const Data &scores, Data &middle,
                     int rows, int intermediate) const = 0;
    virtual ~CudaMoeActivation() = default;
};

// Run accepts FP32 gate/up in expert order with equally permuted scores.
// Writing the result to FP16 matches a later round-to-nearest gather.
struct CudaExpertOrderedFp16Activation : public CudaMoeActivation {};

struct CudaMarlinMxfp8Weights {
    const uint32_t *codes;
    const uint8_t *scales;
};

// A prepared layout owns the grouped expert matrices. Scratch belongs to the
// call so graphs and concurrent requests never share mutable routing state.
struct CudaGroupedMxfp8Moe {
    virtual size_t WorkspaceInts(int rows, int topk) const = 0;
    virtual void Run(const Data &input, Data &output, const Data &indices, const Data &scores,
                     Data &gateUp, Data &middle, int *scratch, const CudaMoeActivation &activation) const = 0;
    virtual ~CudaGroupedMxfp8Moe() = default;
    // Backends with grouped Marlin weights can share them with native prefill.
    virtual CudaMarlinMxfp8Weights MarlinWeights(bool downProjection) const { return {}; }
    // Leaves contiguous [token, route, hidden] BF16 down-projection rows in gateUp.
    // Callers can combine route reduction with the next operation.
    virtual void ProjectRoutes(const Data &input, const Data &indices, const Data &scores, Data &gateUp,
                               Data &middle, int *scratch, const CudaMoeActivation &activation) const = 0;
};
std::unique_ptr<CudaGroupedMxfp8Moe> PrepareCudaGroupedMxfp8Moe(Data **weights, int count);

bool RunCudaNvfp4MarlinMoe(const Data &input, Data &gateUp, Data &middle, Data &output,
                           Data **weights, int count, const Data &indices, const Data &scores,
                           int rows, int topK, float swigluLimit, MoeActivationPrecision precision);

bool PrepareCudaMergeMOE(Data **weights, int weightsBatch);
void ReleaseCudaMergeMOE(Data **weights, int weightsBatch);
void DoCudaMergeMOE(const Data &input, Data &output, const Data &indices, const Data &scores,
                    Data &gateUp, Data &middle, Data **weights, int weightsBatch,
                    const CudaMoeActivation &activation, const CudaGroupedMxfp8Moe *grouped = nullptr,
                    int *workspace = nullptr);

bool RunCudaMarlinMoeWithActivation(const Data &input, Data &output, const Data &indices, const Data &scores,
                                   Data &gateUp, Data &middle, Data **weights, int weightsBatch,
                                   const CudaMoeActivation &activation);
// The direct row table covers small batches. Grouped local prefill uses
// negative expert IDs for routes owned by another rank.
inline constexpr int CudaMarlinDirectMaxRows = 9;
bool RunCudaMarlinMoeWithActivation(const Data &input, Data &output, const Data &indices, const Data &scores,
                                   Data &gateUp, Data &middle, Data **weights, int weightsBatch,
                                   const CudaMoeActivation &activation, bool skipAbsent);
// Stable slot tables for indexed FP32 projection. Owners may refill the payload
// between calls. NVFP4 uses block-16 records; FP8 uses separate block scales.
struct CudaIndexedMoeSlots {
    uint8_t **gate, **down;
    float **gateScales, **downScales;
    int gateBlockM, gateBlockK, downBlockM, downBlockK;
};
void CudaMoeGraphSlotGate(const CudaIndexedMoeSlots &, float *input, const int *slots, float *output,
                          int rows, int top, int hidden, int intermediate, CUstream_st *stream);
void CudaMoeGraphSlotDown(const CudaIndexedMoeSlots &, float *middle, const int *slots, float *output,
                          int routes, int hidden, int intermediate, CUstream_st *stream);
bool RunCudaIndexedMoeSlots(const CudaIndexedMoeSlots &slots, const Data &input, const Data &indices,
                            const Data &scores, Data &gateUp, Data &middle, Data &output,
                            int intermediate, const CudaMoeActivation &activation);
bool RunCudaIndexedMoeWithActivation(const Data &input, Data &output, const Data &indices,
                                     const Data &scores, Data &gateUp, Data &middle, Data **weights,
                                     int weightsBatch, const CudaMoeActivation &activation);
bool RunCudaGroupedBlockFp8Moe(const Data &input, const Data &indices, const Data &scores,
                               Data &scratch, Data &output, Data **weights, int count);
bool RunCudaPackedNvfp4Decode(const Data &input, const Data &indices, const Data &scores,
                              Data &middle, Data &output, Data **weights, int count);
void ReleaseCudaPackedNvfp4Slots(const Data &owner);
bool TryCudaSm70Nvfp4Decode(const Data &input, const Data &indices, const Data &scores,
                            Data &middle, Data &output, Data **weights, int count, float sharedScale);
void RunCudaSm70PackedMoe(const Data &input, const Data &indices, const Data &scores, Data &output,
                         Data &activation, Data &projected, Data &metadata, Data **weights, int count);
bool PrepareCudaBlockFp8MarlinMoe(Data **weights, int count);
bool RunCudaBlockFp8MarlinMoe(const Data &input, const Data &indices, const Data &scores,
                              Data &activation, Data &projection, Data &routing, Data &output,
                              Data **weights, int count);
bool RunCudaBlockFp8MarlinMoe(const Data &input, const Data &indices, const Data &scores,
                              Data &activation, Data &projection, Data &routing, Data &output,
                              Data **weights, int count, const Data *sharedDown, const Data *sharedGate);
bool RunCudaResidentFp8Swiglu(const Data &input, const Data &indices, const Data &scores,
                              Data &middle, Data &output, Data **weights, int count);
// Full local expert tables with unmasked routes. The hybrid graph has a
// [batch, sequence, hidden] input, the GPU executor uses [rows, hidden].
bool CanUseLocalFp8Swiglu(const Data &input, const Data &indices, const Data &scores,
                         const std::vector<Data *> &weights, int device);
bool GetCudaIndexedMoeSlots(Data **weights, int weightsBatch, CudaIndexedMoeSlots &slots);
bool GetCudaVectorizedFp8MoeSlots(Data **weights, int weightsBatch, CudaIndexedMoeSlots &slots);
bool GetCudaBlockFp8MarlinSlots(Data **weights, int count, CudaIndexedMoeSlots &slots);
bool PrepareCudaIndexedMoeWeights(Data **weights, int weightsBatch);
void ReleaseCudaIndexedMoeWeights(Data **weights);
void ReleaseCudaNvfp4ExpertTables(const Data *weight, int device);
// A pointer table becomes invalid when any of its expert weights moves.
inline void RetireCudaNvfp4ExpertTable(const Data &owner) {
    if (owner.dataDevice == CUDA && owner.cudaData && !owner.isFake &&
        (owner.dataType == NVFP4_BLOCK_16_S884 || owner.dataType == NVFP4_BLOCK_16_S884_E4M3 ||
         owner.dataType == NVFP4_BLOCK_16 ||
         owner.dataType == NVFP4_BLOCK_16_E4M3_PACKED || owner.dataType == NVFP4_BLOCK_16_E8M0 ||
         owner.dataType == NVFP4)) {
        ReleaseCudaNvfp4ExpertTables(&owner, owner.dataDeviceIds.empty() ? -1 : owner.dataDeviceIds.front());
    }
}
}
