#include "runtime.h"
#include "utils/utils.h"

namespace fastllm::ernie55 {
void Rank::FinishLayer(Data &residual, Data &post, Data &comb, Data &y, int layer, FeedForwardKind kind,
                     Data &next, bool verifying, bool batchDecode) {
    const int rows = residual.dims[1];
    Data attnResidual, f, fp, fc, fy;
    y.Reshape({1, rows, 4096});
    HcPost(y, residual, post, comb, attnResidual, batchDecode);
    HcPreNorm(attnResidual, layer, HcBranch::FeedForward, f, fp, fc, batchDecode);
    FeedForward(f, layer, kind, fy, verifying);
    fy.Reshape({1, rows, 4096});
    HcPost(fy, attnResidual, fp, fc, next, batchDecode);
}
void Rank::Decode(Data &hidden, int start, const DecoderLayers &decoderLayers, std::vector<LayerCache> &cache,
                  Data &logits, std::array<Data,3> *features, bool verifying) {
    Data *res = &hidden;
    Data next;
    for (int layer = 0; layer < int(decoderLayers.size()); ++layer) {
        Data x, post, comb, y;
        HcPreNorm(*res, layer, HcBranch::Attention, x, post, comb);
        cache[layer].provisional = verifying;
        Attention(x, layer, decoderLayers[layer].attention, start, cache[layer], y);
        FinishLayer(*res, post, comb, y, layer, decoderLayers[layer].feedForward, next, verifying);
        res = &next;
        if (features && layer >= 40) {
            const int rows = res->dims[1], keep = recording ? rows : std::min(rows, 128);
            Data tail;
            tail.FakeFrom(*res, size_t(rows - keep) * res->strides[1] * res->unitSize);
            tail.Resize({1, keep, 4, 4096});
            AssertInFastLLM(FastllmCudaDeepSeekV4HcMean(tail, (*features)[layer - 40]),
                            "ERNIE draft feature capture failed");
        }
    }
    if (recording) recording->Terminal(*res);
    Head(*res, logits, false, verifying);
}
} // namespace fastllm::ernie55
