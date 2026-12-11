#pragma once
#include <cstdlib>
#include <cstring>

namespace fastllm_gguf_mmq {

// DP4A MMQ quantizes activations. The SM120 TMA path also requantizes weights.
inline bool GgufW8A8Enabled() {
    static const bool enabled = [] {
        const char *value = std::getenv("FASTLLM_GGUF_W8A8");
        return value == nullptr || std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

} // namespace fastllm_gguf_mmq
