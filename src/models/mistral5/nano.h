#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace fastllm::mistral5 {
struct Vision;
size_t visionBytes(const std::shared_ptr<Vision> &vision);
const void *encodeImage(std::shared_ptr<Vision> &vision, const std::string &path, int device,
                        const float *input, int width, int height, int offset, int total);

struct Config {
    const char *directory = nullptr;
    int device = 0, maxTokens = 8192, batch = 1;
    int slots = 512, residentTokens = 0, prefillTokens = 4096;
    size_t budget = 0, hostBytes = SIZE_MAX;
    bool prefix = false;
    int records = 0;
    size_t prefixBytes = 0;
    int pipeline = -1, mtp = 0, tensor = -1, backend = 0; // auto, P2P, NCCL
    int readers = 24;
};
struct Sampling {
    float temperature = 0;
    int topK = 0;
    float topP = 1;
};
struct Prompt {
    const int *ids;
    int count;
    Sampling sampling{};
    int lane = -1; // choose an idle lane, or supply a specific idle lane
    int token = -1, reused = 0;
};
struct Stats {
    uint64_t hits, misses, gpuBytes, hostBytes, slots, reused, baseSlots, elastic, backend; // 0 off, 1 P2P, 2 NCCL, 3 host
};
// Larger batches use ordinary decode or adaptive greedy verification.
inline constexpr int MaxUniformDraftBatch = 4;
inline constexpr int MaxDecodeBatch = 64;
struct DraftStats {
    uint64_t drafted, accepted, batches[MaxDecodeBatch][4]; // [batch-1][maximum draft width], 0 is ordinary decode
};
class Engine;
Engine *open(const Config &);
} // namespace fastllm::mistral5
