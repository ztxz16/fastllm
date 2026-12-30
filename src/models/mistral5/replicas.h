#pragma once
#include "nano.h"

namespace fastllm::mistral5 {
// The supervisor creates a fresh anonymous file per group, before fork.
// No CUDA state, KV, sampling state or cache indices cross process boundaries.
Engine *openReplica(const Config &, int fd);

class ReplicaWeights {
    int fd;
    size_t ready = 0, requested;
    bool locked = false;
public:
    ReplicaWeights(int file, size_t bytes);
    bool needsLoad(size_t start) const { return start >= ready; }
    ReplicaWeights(const ReplicaWeights &) = delete;
    void publish();
    ~ReplicaWeights();
};
}
