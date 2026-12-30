#pragma once
#include "device.cuh"
#include "storage.cuh"

namespace fastllm::mistral5 {

// A device kernel avoids queueing tiny cross-device copies behind
// outstanding PCIe reads in a captured graph.
template <class T>
__global__ void PullTile(T *dst, const T *src, int count, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[blockIdx.y * count + i] = src[blockIdx.y * stride + i];
}

// Attention only needs the peer stream and borrowed workspace.
struct PeerStream {
    explicit PeerStream(int device) : peer(device) {}
    int peer;
    int scratchRows = 0;
    bool splitDense = false;
    Work work{};
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr, done = nullptr;

    void begin(cudaStream_t s) {
        check(cudaEventRecord(ready, s));
        DeviceGuard guard(peer);
        check(cudaStreamWaitEvent(stream, ready));
    }

    // Event edges join the second stream back into the owner's CUDA graph.
    template<class Fn>
    void fork(cudaStream_t owner, Fn fn) {
        begin(owner);
        DeviceGuard guard(peer);
        fn();
        check(cudaEventRecord(done, stream));
    }

    void join(cudaStream_t owner) { check(cudaStreamWaitEvent(owner, done)); }
};

} // namespace fastllm::mistral5
