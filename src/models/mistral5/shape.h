#pragma once
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace fastllm::mistral5 {
inline constexpr std::string_view Pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
constexpr int Vocab = 262144;
constexpr int DraftCommon = 49152;
constexpr int Hidden = 3072, Streams = 3;
constexpr int Heads = 24, K = 128, V = 64, Steps = 3;
constexpr int Q = Heads * K, Keys = Steps * Q, Values = Steps * Heads * V;
constexpr int Conv = Q + Keys + Values, Gated = Conv + Heads * V;
constexpr int GDP = Gated + Heads * (1 + Steps);
constexpr int AttnHeads = 16, Head = 256, Index = 128, Top = 2048;
constexpr int SparseLayers = 8;
constexpr size_t KvRowBytes = SparseLayers * 2 * Head * sizeof(uint16_t);
constexpr int Queries = AttnHeads * Head, QKV = Queries + 2 * Head;
constexpr int CacheRow = 2 * Head + Index;
constexpr int Sparse = QKV + Index * 5 + 4;
constexpr int IndexPitch = (Sparse - QKV + 7) / 8 * 8; // aligned BF16 peer queries
constexpr int Latent = 768, Experts = 512, Selected = 10, ExpertDim = 4096, DenseDim = 12288;
constexpr int Splits = 32, Tile = Top / Splits;
constexpr int ProjectionRows = 64;
// Wide speculative passes include the required token for every lane.
constexpr int WideVerifyRows = 80, MaxVerifyRows = 96;
constexpr int MaxPrefill = 4096;
static_assert(MaxPrefill * Heads * V <= ProjectionRows * AttnHeads * Splits * (Head + 2));
constexpr size_t MatrixSize = ExpertDim * Latent;
constexpr size_t ExpertBytes = MatrixSize + MatrixSize / 16;
constexpr float Eps = 1.0e-5f;

struct Expert {
    // Match the consolidated checkpoint so each validated record can
    // be read and transferred in one contiguous operation.
    unsigned char w1[MatrixSize / 2], s1[MatrixSize / 32];
    unsigned char w2[MatrixSize / 2], s2[MatrixSize / 32];
};
static_assert(sizeof(Expert) == ExpertBytes);
}
