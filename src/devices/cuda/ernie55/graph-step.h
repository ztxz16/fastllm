#pragma once

namespace fastllm::ernie55 {
// Device ABI shared by the request binder and captured attention kernels.
// HCA uses [window, compressed, raw KV, raw scores]; DSA uses [latent, RoPE, index] or [K, V, index].
struct GraphLayerKV {
    void *ptr[4];
    int windowOrigin;
};
struct GraphStep {
    int position, length;
    GraphLayerKV layers[43];
};
} // namespace fastllm::ernie55
