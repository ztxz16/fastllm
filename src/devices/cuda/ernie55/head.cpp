#include "backend.h"
#include "kernels.h"
#include "utils/utils.h"

namespace fastllm::ernie55 {
void CudaLayerBackend::Head(Data &residual, Data &logits, bool draft, bool allRows, Data *contraction, bool gather) {
    const int rows = residual.dims[1];
    Data last, scratch, norm;
    Data &contract = contraction ? *contraction : scratch;
    if (!allRows) Split(residual, 1, rows - 1, rows, last);
    const std::string prefix = draft ? "model.mtp." : "model.";
    const auto p = prefix + "mhc_contract.hc_head_";
    AssertInFastLLM(
        MhcHead(allRows ? residual : last, W(p + "fn"), W(p + "scale"), W(p + "base"), contract),
        "ERNIE mHC final contraction failed");
    RMSNorm(contract, W(prefix + "norm.weight"), 1e-6f, norm);
    Data unscaled;
    Project(norm, "lm_head.weight", unscaled);
    auto &ranges = W("model.lm_head.multimax_ranges"), &scale = W("model.lm_head.multimax_ts");
    if (gather && size > 1) {
        const int width = unscaled.Count(0) / rows;
        Data packed(unscaled.dataType, {size, rows, width});
        packed.ToDevice(CUDA, {device}, false);
        packed.Allocate(false);
        AssertInFastLLM(FastllmNcclAllGather(unscaled.cudaData, packed.cudaData, rows * width, unscaled.dataType, device),
                        "ERNIE batched vocabulary gather failed");
        if (id == 0) UnpackLogits(packed, ranges, scale, logits);
        return;
    }
    ToDataType(unscaled, logits, FLOAT32);
    MultiMax(logits, ranges, scale);
    if (gather) logits.Reshape({rows, int(logits.Count(0) / rows)});
}
// Each TP rank owns contiguous vocabulary columns, while the sampler expects
// complete rows in token ID order. Rank zero draws the shared token.
void CudaLayerBackend::GatherLogits(const Data &local, int rows, Data &full) const {
    const int width = local.Count(0) / rows;
    if (size == 1) {
        full.FakeFrom(local, 0);
        full.Resize({rows, width});
        return;
    }
    full.ToDevice(CUDA, {device}, false);
    full.Resize({size, rows, width});
    full.Allocate(false);
    AssertInFastLLM(FastllmNcclAllGather(local.cudaData, full.cudaData, rows * width, FLOAT32, device),
                    "ERNIE vocabulary gather failed");
    if (rows > 1) PermuteSelf(full, {1, 0, 2});
    full.Reshape({rows, size * width});
}

} // namespace fastllm::ernie55
