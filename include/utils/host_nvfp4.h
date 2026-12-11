#pragma once
#include "fastllm.h"
#include <functional>

namespace fastllm {
size_t HostExpertPinBudget(const char *luid, unsigned nodeMask, size_t &pageSize);
bool HostExpertPinHeadroom();
bool HostNVFP4DecodeSupported(DataType activation);
// CPU branch of a typed exchange. Payload is the current physical host home.
void HostExchangeDecodeRows(const Data &weight, const float *input, float *output,
                            int first, int last, bool gate, DataType activation, const uint8_t *payload);
void HostNVFP4DecodeRows(const Data &weight, const float *input, float *output,
                         int first, int last, bool gate, DataType activation,
                         const uint8_t *payload = nullptr);

struct HostNVFP4PrefillTask {
    const Data *gate = nullptr;
    const Data *down = nullptr;
    const uint8_t *gatePayload = nullptr;
    const uint8_t *downPayload = nullptr;
    const int *order = nullptr;
    int count = 0;
    int numaNode = 0;
};

struct HostNVFP4PackedPrefillTask {
    const uint8_t *const *gateShards = nullptr;
    const uint8_t *const *downShards = nullptr;
    int numShards = 0;
    const int *order = nullptr;
    int count = 0;
    int routeOffset = 0; // offset in flat midBf16 [totalRoutes, inter]
};

void HostNVFP4HalfToFloat(const uint16_t *src, float *dst, size_t count);

void HostNVFP4PrefillGrouped(const std::vector<HostNVFP4PrefillTask> &tasks,
                             const float *input, const float *scores, float *output,
                             int rows, int topk, int hidden, int inter,
                             DataType activation,
                             const std::vector<std::vector<int>> &numaWorkers = {},
                             const std::function<void()> &whileRunning = {}, double *workerUs = nullptr);

void HostNVFP4PackedPrefillGrouped(const std::vector<HostNVFP4PackedPrefillTask> &tasks,
                                   int totalCpuRoutes,
                                   const float *input, const float *scores, float *output,
                                   int rows, int topk, int hidden, int inter,
                                   const std::vector<std::vector<int>> &numaWorkers = {},
                                   const std::function<void()> &whileRunning = {});
}
