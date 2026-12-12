#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace fastllm { class Data; }

// Convert a host expert before its first device allocation.
bool FastllmCudaPackSm70Nvfp4Expert(fastllm::Data &weight, const std::string &modelType,
                                   const std::string &name, int device);
bool FastllmCudaPackSm70Nvfp4Expert(fastllm::Data &weight, const std::string &modelType,
                                   const std::string &name, const std::vector<int> &devices);

// Run the row-major block-16 linear without changing the expert table's weight layout.
bool FastllmCudaHalfExpertLinearNVFP4Block16(const fastllm::Data &input, const fastllm::Data &weight,
                                        fastllm::Data &output);

struct FastllmNvfp4ScaleRun {
    int endRow;
    float scale;
};
using FastllmNvfp4ScaleRuns = std::vector<FastllmNvfp4ScaleRun>;
using FastllmNvfp4PrefillPlan = std::unordered_map<const fastllm::Data *, FastllmNvfp4ScaleRuns>;

class FastllmCompactMarlinCache;
std::shared_ptr<FastllmCompactMarlinCache> FastllmCreateCompactMarlinCache();
bool FastllmCudaCompactMarlinLinear(FastllmCompactMarlinCache &cache, const FastllmNvfp4PrefillPlan &plan,
        const fastllm::Data &weight, const void *input, void *output, int rows, int columns, int inner);

// The original layout can be converted in place; compact BF16 keeps a second
// copy for decode. Callers supply their default when the shared switch is unset.
bool FastllmCudaNvfp4MarlinEnabled(bool defaultEnabled);
void FastllmCudaPlanNvfp4Prefill(FastllmNvfp4PrefillPlan &plan, const fastllm::Data &weight);

// Forward-local compact NVFP4 policy. Nested target verification restores the
// draft's policy on return. Equal-length prompts share each unpacked panel.
class FastllmCudaNvfp4Scope {
    const FastllmCudaNvfp4Scope *previous;
public:
    const FastllmNvfp4PrefillPlan &plan;
    const bool batched;
    // Verifier cohorts use two or three rows. Keep the existing public field offsets.
    const unsigned char verifyRows;
    const int promptRows;
    FastllmCompactMarlinCache *const marlin;

    explicit FastllmCudaNvfp4Scope(const FastllmNvfp4PrefillPlan &plan, bool batched = false,
                                   int promptRows = 0, FastllmCompactMarlinCache *marlin = nullptr);
    FastllmCudaNvfp4Scope(const FastllmNvfp4PrefillPlan &plan, bool batched, int promptRows,
                          FastllmCompactMarlinCache *marlin, int verifyRows);
    ~FastllmCudaNvfp4Scope();
    static bool IsBatched();
    FastllmCudaNvfp4Scope(const FastllmCudaNvfp4Scope &) = delete;
    FastllmCudaNvfp4Scope &operator=(const FastllmCudaNvfp4Scope &) = delete;
};
