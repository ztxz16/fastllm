#pragma once
#include "magi.h"
#include <cstdlib>
namespace fastllm::magi2 {
struct HostBatch {
    int rows, heads, threads;
    vector<int> ids;
    vector<float> probs;
    vector<uint16_t> input, output;
    struct Release {
        void operator()(uint16_t *p) const { std::free(p); }
    };
    std::unique_ptr<uint16_t[], Release> packed, hidden, result;
    vector<int> perm;
    HostBatch(int rows, int heads, int threads) : rows(rows), threads(threads) { resize(heads); }
    // Per-head matrix scratch is independent of the final head count.
    void resize(int count) {
        heads = count;
        ids.resize(size_t(rows) * heads * 8);
        probs.resize(ids.size());
        input.resize(size_t(rows) * heads * 512);
        output.resize(input.size());
    }
    void compute(const Checkpoint &, const string &);
};
} // namespace fastllm::magi2
