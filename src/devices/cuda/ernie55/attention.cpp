#include "backend.h"
#include "kernels.h"
#include "utils/utils.h"

namespace fastllm::ernie55 {
void GraphAttentionBuffers::InitAttentionBuffers(int device, int heads, int batch, int capacity, bool sparse) {
    auto init = [&](Data &x, DataType type, const std::vector<int> &shape) {
        x.dataType = type;
        x.UpdateUnitSize();
        x.Resize(shape);
        x.ToDevice(CUDA, {device}, false);
        x.Allocate(true);
    };
    hcaBlocks = sparse ? (std::clamp(capacity, 1, 1 << 20) + 127) / 128 : 2048 / 128;
    init(hca.heads, BFLOAT16, {1, batch, heads, 512});
    init(dsa.heads, BFLOAT16, {1, batch, heads, 256});
    constexpr int stepWords = sizeof(GraphStep) / sizeof(int);
    if (batch == 1) {
        // The same rank replays dense and sparse graphs. Selected DSA also uses
        // this storage for its FP32 score and value-reduction workspace.
        init(selected, INT32, {2176});
        init(attentionScores, FLOAT32, {heads, 2176 + (2176 / 64) * 256});
        init(step, INT32, {stepWords});
    } else {
        if (sparse) init(selected, INT32, {batch, 2176});
        init(attentionScores, FLOAT32, {batch, heads, 128 + hcaBlocks});
        init(step, INT32, {batch, stepWords});
    }
}

ScopedDispatch CudaLayerBackend::DecodeProjections(int rows) const {
    // On SM120, TP4 block-scaled GEMMs amortize quantization at five to seven rows.
    const bool fp8 = size == 4 && rows >= 5 && rows <= 7 && FastllmCudaRuntimeArch() == 120;
    return ScopedDispatch(fp8 ? 5 : ScopedDispatch::CutlassMinBatch());
}
void CudaLayerBackend::ProjectAttention(Data &x, int layer, AttentionKind kind, bool indexQueries, AttentionIO &io) {
    if (kind == AttentionKind::Hca) ProjectHca(x, layer, io, true);
    else ProjectDsa(x, layer, indexQueries, io, compactDsa);
}
void CudaLayerBackend::Attend(int layer, AttentionKind kind, int start, LayerCache &cache, AttentionIO &io) {
    if (kind == AttentionKind::Hca) AttendHca(layer, start, cache, io);
    else if (compactDsa) AbsorbedDsa(layer, start, cache, io);
    else AttendDsa(layer, start, cache, io);
}
void CudaLayerBackend::GraphAttention(GraphAttentionBuffers &g, int layer, AttentionKind kind, bool sparse, int batch) {
    if (kind == AttentionKind::Hca) GraphHca(g, layer, sparse, batch);
    else GraphDsa(g, layer, sparse, batch);
}
void CudaLayerBackend::FinishAttention(int layer, AttentionKind kind, AttentionIO &io, Data &out, bool batchDecode) {
    const auto p = "model.layers." + std::to_string(layer) + ".self_attn.";
    Data z, grouped;
    auto &o = io.heads;
    VhaProject(o, W(p + "vha_postmix_U"), z);
    Reduce(z);
    VhaFinish(o, W(p + "vha_postmix_V"), z);
    Data *gated = &o;
    if (kind == AttentionKind::Hca) {
        AssertInFastLLM(ErnieWoA(o, W(p + "linear_o_group_proj"), 8 / size, grouped, batchDecode),
                        "ERNIE grouped HCA output projection failed");
        gated = &grouped;
    }
    gated->Reshape(io.gate.dims);
    SigmoidMulTo(*gated, io.gate);
    Project(*gated, p + "o_proj.weight", out);
    Reduce(out);
    if (kind == AttentionKind::Dsa)
        o.Reshape({1, io.gate.dims[0], 64 / size, 256});
}
bool CudaLayerBackend::HasDsaMapping(int layer) const {
    return weights.count("model.layers." + std::to_string(layer) + ".self_attn.kv_b_proj.weight.bf16");
}
void CudaLayerBackend::Attention(Data &x, int layer, AttentionKind kind, int start, LayerCache &cache, Data &out) {
    AttentionIO io;
    if (kind == AttentionKind::Hca) {
        ProjectHca(x, layer, io, true);
        AttendHca(layer, start, cache, io);
    } else {
        const bool absorbed = compactDsa || ((start == 0 || !cache.latent.dims.empty()) &&
                                             UseLatentDsaPrefill(x.dims[0]) && HasDsaMapping(layer));
        ProjectDsa(x, layer, start + x.dims[0] > 2176, io, absorbed);
        if (absorbed) AbsorbedDsa(layer, start, cache, io);
        else AttendDsa(layer, start, cache, io);
        if (recording) recording->Dsa(layer, io.latent, io.pe, io.index);
    }
    FinishAttention(layer, kind, io, out);
}
} // namespace fastllm::ernie55
