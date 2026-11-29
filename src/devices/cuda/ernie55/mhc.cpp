#include "backend.h"
#include "kernels.h"
#include "utils/utils.h"
extern "C" bool FastllmCudaDeepSeekV41HcPost(const fastllm::Data &, const fastllm::Data &, const fastllm::Data &,
                                            const fastllm::Data &, fastllm::Data &);

namespace fastllm::ernie55 {
void CudaLayerBackend::HcPreNorm(Data &h, int layer, HcBranch branch, Data &x, Data &post, Data &comb, bool batchDecode) {
    const auto p = "model.layers." + std::to_string(layer) + ".";
    const bool attention = branch == HcBranch::Attention;
    const auto k = p + (attention ? "self_attention_hyper_connection." : "mlp_hyper_connection.");
    auto &fn = W(k + "mapping_proj.weight"), &scale = W(k + "scales"), &bias = W(k + "bias");
    auto &norm = W(p + (attention ? "input_layernorm.weight" : "post_attention_layernorm.weight"));
    if (!FastllmCudaErnie55HcPreNorm(h, fn, scale, bias, norm, x, post, comb, batchDecode)) {
        Data mixed;
        AssertInFastLLM(MhcPre(h, fn, scale, bias, mixed, post, comb),
                        "ERNIE mHC pre failed");
        RMSNorm(mixed, norm, 1e-6f, x);
    }
    x.Reshape({h.dims[1], 4096});
}

void CudaLayerBackend::HcPost(Data &input, Data &streams, Data &post, Data &comb, Data &out, bool batchDecode) {
    const int rows = streams.dims[1];
    if (((batchDecode && rows >= 3) || rows == 8 || rows >= 64) &&
        FastllmCudaDeepSeekV41HcPost(input, streams, post, comb, out)) return;
    DeepSeekV4HcPost(input, streams, post, comb, out);
}
} // namespace fastllm::ernie55
