#pragma once
#include <cstdint>
#include <string>

namespace fastllm {
class Data;
struct BasaltI8Projection {
    std::string path;
    uint64_t codes, scales;
    int in, out;
    int firstValueRow = 0, keyHeads = 0, valueHeads = 0, headDim = 0;
};
void RegisterBasaltI8Projection(Data &weight, const BasaltI8Projection &source);
void RegisterBasaltI8Pair(Data &weight, const BasaltI8Projection &gate, const BasaltI8Projection &up);
void ForgetBasaltI8Projection(const Data &weight);
void ReleaseBasaltI8DeviceCopies(const Data &weight);
bool TryBasaltI8Prefill(const Data &input, Data *const *weights, Data *const *outputs, int count);
bool TryBasaltHcPrefill(const Data &input, const Data &block, const Data &previous, float eps,
                        Data &residual, Data &scales, const Data &affine, Data &down, Data &up,
                        const Data &inject, Data &mixed, Data &injection);
}
