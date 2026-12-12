#pragma once
#include "devices/cuda/qwen4-decode-fusion.h"
#include <cstdlib>
#include <cstring>

namespace fastllm::qwen4 {

#if defined(USE_CUDA) && !defined(USE_ROCM)
// The flag is process-wide: graph capture and the cached per-device workspaces
// must agree on the reduction policy for their entire lifetime.
inline bool Sm70StrictReduction() {
    static const bool enabled = [] {
        const char *value = std::getenv("FASTLLM_SM70_STRICT_REDUCTION");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

void ReleaseSm70PackedWeights(Data &owner);
void RetireSm70ScaleTables(uint8_t **gate, uint8_t **down);

// 2-kernel SM70 DFlash PrecomputeAllKv: fuses BatchCopy + fc + Half2BF16 + RMSNorm + BF162Half
// into 1 kernel, and allKv + Half2BF16 into 1 kernel.
bool PrepareSm70DFlashFcTp4(int rootDevice, const Data &fcWeight, const void **peerShards);
bool TrySm70DFlashPrecomputeAllKv(
    int deviceId,
    int rows,
    const std::vector<Data> &features,
    const Data &fcWeight,
    const Data &normWeight,
    const Data &allKvWeight,
    float eps,
    Data &scHalf,
    Data &outAllKv,
    bool tp4FcSharded = false);

bool CanShardSm75HalfPle(const Data &key, const Data &value, int deviceId, int rows);
bool CanShardSm75Fp8Ple(const Data &key, const Data &value, int deviceId, int rows);
// SM70 TP4 direct NVLink P2P ring-buffer transport for parallel Draft LM Head (2..4 ranks).
bool FastllmSm70Tp4DraftHeadSend(const void *hiddenData, size_t bytes);
bool FastllmSm70Tp4DraftHeadRecv(void *packedPeerDst, size_t perPeerBytes);
bool FastllmSm70Tp4DraftHeadPeerWaitLoad(int rank, void *hiddenDst, size_t bytes);
bool FastllmSm70Tp4DraftHeadPeerPublish(int rank, const void *packedSrc, size_t bytes);

// SM70 TP4 zero-event inline-tagged TagU64 NVLink sync for multi-GPU Draft CUDA Graph (4 ranks).
bool FastllmInitSm70Tp4DraftSync(const std::vector<int> &devices);
bool FastllmSm70Tp4DraftBroadcast(const void *src, size_t bytes);
bool FastllmSm70Tp4DraftPeerWaitLoad(int rank, void *dst, size_t bytes);
bool FastllmSm70Tp4DraftPeerPush(int rank, const void *src, size_t bytes);
bool FastllmSm70Tp4DraftRootWaitSumBf16(const void *localPartial, void *outBf16, size_t numBf16);
bool FastllmSm70Tp4DraftRootWaitRecv(void *peerDstBase, size_t perPeerBytes);
bool FastllmSm70Tp4DraftDynConvBroadcast(const Data &source, const Data &dynamicProjection,
                                         const Data &baseKernel, Data &output,
                                         int side, int blockSize, int groupSize, int kernelSize, int deviceId);
bool FastllmSm70Tp4DraftConvAddRmsNormBroadcast(const Data &source, const Data &dynamicProjection,
                                                const Data &baseKernel, Data &residualInOut,
                                                const Data &normWeight, Data &normOut,
                                                int blockSize, int groupSize, float eps,
                                                Data *headFp16Out = nullptr);
bool FastllmSm70Tp4DraftRootWaitSumConvAddRmsNorm(const Data &localPartial, Data &sumScratch,
                                                  const Data &dynamicProjection,
                                                  const Data &baseKernel, Data &residualInOut,
                                                  const Data &normWeight, Data &normOut,
                                                  int blockSize, int groupSize, float eps,
                                                  bool doHeadBroadcast,
                                                  Data *headFp16Out = nullptr);

// Exact FP16 DFlash TopK. The caller supplies zeroed, stream-local scratch.
bool TrySm70DFlashTopK1(const void *logitsHalf, int *outIds, float *outScores,
                        int rows, int channels, int topk, int globalIdOffset,
                        void *scratch, size_t scratchBytes);

// Fused SM70 BF16 x (FP16|BF16) -> FP32 (BF16-rounded) small-row Linear for DFlash candidate selector projection.
bool TrySm70LinearBf16Fp16ToFp32(const Data &input, const Data &weight, Data &output, int deviceId);

// Fused SM70 Draft BF16 Embedding + Layer-0 RMSNorm (replaces EmbeddingToFloat + Float2Bf16 + RMSNorm).
bool FastllmSm70DraftEmbedRmsNormBf16(const Data &tokenIds, const Data &embedWeight,
                                      const Data &normWeight, float eps,
                                      Data &hiddenOut, Data &normOut);

#endif

} // namespace fastllm::qwen4
