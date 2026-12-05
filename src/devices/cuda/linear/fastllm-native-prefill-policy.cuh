#pragma once
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

namespace fastllm_native_prefill {
// An unset switch selects the validated automatic policy. Any explicit value
// other than 1/true disables it, including 0. This never bypasses CanRun.
inline bool ResolvePrefillSwitch(const char *value, bool automatic) {
    return value ? (!std::strcmp(value, "1") || !std::strcmp(value, "true")) : automatic;
}
// Column parallel splits the output channels, row parallel splits the input
// channels. The replicated hidden dimension is unchanged in both layouts.
inline bool FullOrHalfWidth(int local, int full, bool allowHalf = true) {
    return local == full || (allowHalf && local == full / 2);
}
inline bool NativeMlpProjection(int n, int k, bool allowShards = true) {
    return (k == 5120 && FullOrHalfWidth(n, 34816, allowShards)) ||
           (n == 5120 && FullOrHalfWidth(k, 17408, allowShards));
}
inline bool AutomaticLinearPrefill(int bits, int major, int minor, int m, int n, int k) {
    if (major != 12 || minor != 0 || m > 4096) return false;
    if (bits == 8) {
        if (m < 32) {
            // At half width the short reduction and attention QKV repay activation
            // quantization first. GDN QKV still fits one weight-only tile at 16 rows.
            return m >= 16 && ((n == 5120 && k == 3072) ||
                   (k == 5120 && (n == 7168 || (n == 8192 && m > 16))));
        }
        return NativeMlpProjection(n, k) ||
               (k == 5120 && (FullOrHalfWidth(n, 16384) || FullOrHalfWidth(n, 14336))) ||
               (n == 5120 && FullOrHalfWidth(k, 6144));
    }
    return bits == 4 && m >= 9 && NativeMlpProjection(n, k);
}
inline bool AutomaticGdnPrepare(int major, int minor, int batch, int heads, int chunks,
                                int chunkSize, int headDim) {
    return major == 12 && minor == 0 && batch == 1 && heads == 48 &&
           chunks >= 1 && chunks <= 64 && chunkSize == 64 && headDim == 128;
}
inline const char *LinearPrefillOverride(int bits) {
    return std::getenv(bits == 8 ? "FASTLLM_CUDA_NATIVE_FP8_PREFILL" : "FASTLLM_CUDA_NATIVE_NVFP4_PREFILL");
}
inline bool LinearPrefillEnabled(int bits, int m, int n, int k, bool needsFp4Repack = false) {
    const char *value = LinearPrefillOverride(bits);
    if (value) return ResolvePrefillSwitch(value, false);
    // Converting Marlin weights on every call costs more than a single
    // 128-row GEMM tile saves. Larger row batches can amortize a full-width repack.
    if (needsFp4Repack && (m < 256 || !NativeMlpProjection(n, k, false))) return false;
    // Reject decode and unvalidated shapes without querying the CUDA device.
    if (!AutomaticLinearPrefill(bits, 12, 0, m, n, k)) return false;
    int device = 0, major = 0, minor = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess)
        return false;
    return AutomaticLinearPrefill(bits, major, minor, m, n, k);
}
} // namespace fastllm_native_prefill
