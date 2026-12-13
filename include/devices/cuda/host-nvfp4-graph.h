#pragma once
#include "fastllm.h"
#include <functional>

namespace fastllm {
struct MoeExchangeLoad;
// A decode graph stages the selected compact expert records after the router
// runs. All serial layers of a request share one fixed-address transfer buffer.
class HostNVFP4Graph {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    HostNVFP4Graph();
    ~HostNVFP4Graph();
    // Empty means ineligible. A true entry needs host staging; a false entry
    // uses the resident expert segment on the backbone GPU.
    static std::vector<bool> StagedLayers(const std::vector<std::vector<Data *>> &layers,
                                          const std::vector<std::string> &placements, int device,
                                          const MoeExchangeLoad *load = nullptr);
    // Validate all graph segments before transferring any weight ownership.
    static std::vector<bool> PrepareExchange(const std::vector<std::vector<Data *>> &layers,
                                             const std::vector<std::string> &placements, int device, int topk,
                                             MoeExchangeLoad *load = nullptr);
    void *Prepare(int layer, const std::vector<Data *> &weights, const Data &input,
                  const Data &index, const Data &score, Data &output);
    void *Child(int layer) const;
    // Both children read the layer input and write disjoint outputs. Their
    // common successor (the existing ordered add) waits for both branches.
    // Returns null when the caller should keep its serial composition.
    void *ParallelChild(int layer, void *independent);
    void AppendChildren(std::vector<const void *> &children, int layer, void *shared) {
        if (auto *fork = ParallelChild(layer, shared)) children.push_back(fork);
        else {
            children.push_back(shared);
            children.push_back(Child(layer));
        }
    }
    // Wake parked host weight producers before a composed graph is submitted.
    void WakeForReplay();
    bool Launch(int layer);
    // Run once after all expert consumers, before Finish. The callback
    // submits independent tail work (e.g. logits) on the per-thread stream.
    void OverlapCacheUpdate(const std::function<void()> &tail);
    void Finish();
};
}
