#pragma once

#include "utils/moe_prefill_precision.h"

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

// Below this many input rows, routing and the sliced down projection favor W4A16.
constexpr int MinW4A4Rows = 96;

// Execute opt-in SM120 TMA NVFP4 W4A4 routed MoE (returns false to fall back to W4A16).
bool ExecutePrefill(const PrefillParams &params);

// Each independently sorted chunk stores eight route slots per tile, an expert ID
// per tile and the number of padded routes. The metadata lives in the activation workspace.
constexpr int RouteChunk = 256;
// The route packer initializes each tile with int4 stores.
constexpr int RouteChunkStride = RouteChunk * 9 + 4;
inline size_t RoutePlanInts(int routes) { return size_t(routes) * 9 + 4 * ((routes - 1) / RouteChunk + 1); }

// Routed FP16 projections read the same native weights in decode, verification and prefill fallback.
void GateW4A16(const WeightsView &w, const void *input, bool floatInput, bool direct, const int *ids,
               int routes, int topk, float limit, void *output, bool fused, const int *plan, void *stream);
void DownW4A16(const WeightsView &w, const void *input, const int *ids, const float *scores, int routes,
               float *output, bool direct, const int *plan, void *stream);

Nvfp4PrefillMode GetW4A4Mode();
void SetW4A4Mode(Nvfp4PrefillMode mode);
inline bool IsOptInW4A4Active() { return GetW4A4Mode() != Nvfp4PrefillMode::Disabled; }

struct OptInW4A4Scope {
    Nvfp4PrefillMode previous;
    explicit OptInW4A4Scope(Nvfp4PrefillMode mode) : previous(GetW4A4Mode()) {
        SetW4A4Mode(mode);
    }
    ~OptInW4A4Scope() { SetW4A4Mode(previous); }
    OptInW4A4Scope(const OptInW4A4Scope &) = delete;
    OptInW4A4Scope &operator=(const OptInW4A4Scope &) = delete;
};

} // namespace fastllm::cuda::nvfp4_tma_moe
