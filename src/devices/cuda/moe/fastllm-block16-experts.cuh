// The weights and block scales use the existing NVFP4 E4M3 grouped-Marlin cache.
// All pointers belong to the calling TP rank. Output rows and routing scores stay in slot order.
#pragma once
#include <functional>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
namespace fastllm::cuda::block16 {
enum class Arithmetic { W4A4, W4A8 };
struct Projection {
    const unsigned *weights;
    const unsigned char *scales;
    const float *global;
};
struct Routes {
    int *sorted, *experts, *padded;
    const float *scores;
    int rows, top, expertCount;
};
struct Operation {
    Projection gate, down;
    Routes routes;
    const int *ids;
    const void *input;
    half *gateOutput;
    void *quantized, *output;
    int hidden, intermediate;
    bool floatInput;
    float limit;
    const void *addend = nullptr;
    std::function<void()> beforeReduce = {};
};
bool supported();
int choose(const Operation &op, const std::function<bool()> &reference);
void execute(const Operation &op, Arithmetic arithmetic);
size_t workspaceBytes(int rows, int top, int hidden, int intermediate);
size_t prefillFp4WorkspaceBytes(int rows, int top, int hidden, int intermediate);
bool executePrefillFp4(const Projection &gate, const Projection &down,
                       const int *sorted, const int *gateExperts, const int *downExperts,
                       const int *padded, const float *scores,
                       const void *input, bool floatInput,
                       half *gateOutput, void *quantized,
                       int rows, int top, int expertCount, int hidden, int intermediate,
                       int tileM, float limit, cudaStream_t stream);
} // namespace fastllm::cuda::block16
