#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

namespace fastllm::cuda::nvfp4_tma_moe {

struct WeightsView {
    const uint8_t *gateUpCodes = nullptr;   // [experts, 2 * inter, hidden / 2] raw E2M1
    const uint8_t *gateUpScales = nullptr;  // [experts, (2 * inter) / 128, hidden / 64, 32, 4] swizzled E4M3
    const float *gateGlobal = nullptr;      // [experts] exact checkpoint gate_proj weight_scale_2
    const float *upGlobal = nullptr;        // [experts] exact checkpoint up_proj weight_scale_2
    const uint8_t *downCodes = nullptr;     // [experts, hidden, inter / 2] raw E2M1
    const uint8_t *downScales = nullptr;    // [experts, hidden / 128, inter / 64, 32, 4] swizzled E4M3
    const float *downGlobal = nullptr;      // [experts] exact checkpoint down_proj weight_scale_2
    int experts = 0;
    int hidden = 0;
    int intermediate = 0;
};

struct PrefillParams {
    WeightsView weights;
    const void *input = nullptr;            // [batch, hidden] FP16 or FP32
    bool floatInput = false;
    const int32_t *indices = nullptr;       // [batch, topk]
    const float *scores = nullptr;          // [batch, topk]
    const void *shared = nullptr;           // optional [batch, hidden] FP16 (if sharedGate) or FP32
    const void *sharedGate = nullptr;       // optional [batch] FP16
    float *output = nullptr;                // [batch, hidden] FP32
    int batch = 0;
    int topk = 0;
    float swigluLimit = 0.0f;
    int device = 0;
    int sms = 0;
    void *stream = nullptr;
    std::function<void()> beforeOutputWrite;
};

// Returns true iff compiled with SM120 support and runtime device supports TMA NVFP4 MoE.
bool Supported(int device);

// Swizzle one expert's raw [rows, k/16] E4M3 scales into TMA [rows/128, k/64, 32, 4] u32 layout.
bool SwizzleExpertScales(const uint8_t *src, uint8_t *dst, int rows, int k, void *stream);

// Execute opt-in SM120 TMA NVFP4 W4A4 routed MoE prefill (returns false to fall back to W4A16).
bool ExecutePrefill(const PrefillParams &params);

// Thread-local opt-in scope (strictly OFF by default unless user requests --moe_atype nvfp4 or FASTLLM_MOE_W4A4=1).
bool IsOptInW4A4Active();
void SetThreadOptInW4A4(bool enabled);

struct OptInW4A4Scope {
    bool prev;
    explicit OptInW4A4Scope(bool enabled) : prev(IsOptInW4A4Active()) {
        SetThreadOptInW4A4(enabled);
    }
    ~OptInW4A4Scope() { SetThreadOptInW4A4(prev); }
};

} // namespace fastllm::cuda::nvfp4_tma_moe
