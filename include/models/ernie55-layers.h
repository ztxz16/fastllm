#pragma once
#include <vector>

namespace fastllm::ernie55 {
enum class AttentionKind { Hca, Dsa };
enum class FeedForwardKind { Dense, Moe };

struct DecoderLayer {
    AttentionKind attention;
    FeedForwardKind feedForward;
};
using DecoderLayers = std::vector<DecoderLayer>;
} // namespace fastllm::ernie55
