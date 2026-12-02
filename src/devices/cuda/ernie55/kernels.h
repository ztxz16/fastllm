#pragma once
#include "fastllm.h"
#include "graph-step.h"
bool FastllmCudaErnie55HcPreNorm(const fastllm::Data &x, fastllm::Data &fn, fastllm::Data &scale,
                                 fastllm::Data &base, fastllm::Data &norm, fastllm::Data &output,
                                 fastllm::Data &post, fastllm::Data &comb, bool batchDecode = false);
bool FastllmCudaCutlassBf16Fp8Split(const fastllm::Data &input, fastllm::Data &weight,
                                    fastllm::Data &left, fastllm::Data &right);
namespace fastllm::ernie55 {
bool MhcPre(const Data &x, Data &fn, Data &scale, Data &base, Data &output, Data &post, Data &comb);
bool MhcHead(const Data &x, const Data &fn, const Data &scale, const Data &base, Data &output);
bool ErnieWoA(const Data &input, const Data &weight, int groups, Data &output, bool batchDecode);
bool PrepareDsaMapping(const Data &weight, Data &mapping);
void ProjectDsaLatent(const Data &input, const Data &mapping, bool values, Data &out);
bool SupportsDsaPrefill();
void GraphCommitLatent(const GraphStep *steps, int layer, const Data &latent, const Data &rope, const Data &index);
void GraphAttendLatent(const GraphStep *steps, int layer, const Data &q, const Data &qPe, const Data *ids,
                       const Data &sink, Data &out);
void AttendDsaRows(const Data &q, const Data &qPe, const Data &latent,
                   const Data &rope, const Data &ids, const Data &sink, int first, int position, int rows,
                   Data &out);
void StoreExpandedDsa(const Data &projected, const Data &rope, int first, Data &keys, Data &values);
void *CaptureTail();
void SetCaptureTail(void *node, bool join);
void ProjectPair(const Data &x, Data &left, Data &right, Data &a, Data &b);
void VhaProject(const Data &heads, const Data &u, Data &latent);
void VhaFinish(Data &heads, const Data &v, const Data &latent);
void Route(const Data &a, const Data &b, const Data &bias, const Data &scale, Data &ids, Data &scores);
void ProjectSplit(Data &input, Data &weight, int width, Data &left, Data &right);
void UnpackLogits(const Data &packed, const Data &ranges, const Data &coefficients, Data &output);
void MultiMax(Data &logits, const Data &ranges, const Data &coefficients);
void PackDsaMask(const Data &top, Data &mask, int first);
void ExpandDsaMask(const Data &mask, Data &ids, int position);
void IndexRope(Data &keys, int start, bool neox, const int *position = nullptr, int stride = 0);
size_t HistoryTopKWorkspaceBytes();
struct HistoryCandidates {
    const unsigned *keys, *prefix;
    const int *positions, *count, *uniform;
};
HistoryCandidates CompactHistoryTopK(const unsigned *scores, const int *parallelCount, void *workspace);
void GraphSelectHistory(const GraphStep *step, int layer, const Data &q, const Data &weights,
                        int capacity, Data &scratch, Data &selected);
void GraphSelectedAttention(const GraphStep *step, int layer, const Data &q, const Data &sink,
                            const Data &selected, Data &scores, Data &output);
void BatchHcaRope(const GraphStep *steps, Data &q, Data &kv);
void GraphHcaDecode(const GraphStep *step, int layer, int blocks, const Data &q, const Data &sink,
                    Data &scratch, Data &output, bool shortSingle = false);
void GraphUpdateHca(const GraphStep *step, int layer, const Data &kv, const Data &values, const Data &scores,
                    const Data &ape, const Data &norm);
void GraphDenseDsaDecode(const GraphStep *steps, int layer, const Data &query, const Data &sink, Data &output);
void GraphDsaCache(const GraphStep *step, int layer, const Data &nope, const Data &pe, const Data &values,
                   const Data &index, int heads);
void MergeWindow(const Data &top, int start, int window, Data &selected);
} // namespace fastllm::ernie55
