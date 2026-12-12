#pragma once

namespace fastllm {
class Data;

// Fuses a resident routed result with an independent FP32 shared branch.
bool TryGgufExpertsWithShared(const Data &input, const Data &index, const Data &score,
                              const Data &shared, Data &output, Data &workspace,
                              Data **weights, int count, int layer);

bool LaunchGgufRouterShared(const Data &input, const Data &router, const Data &up, const Data &down,
                             const Data &gate, float scale, Data &ids, Data &scores, Data &hidden,
                             Data &gates, const void *&downPtr);
bool TryGgufRoutedMoe(const Data &input, const Data &router, const Data &up, const Data &down,
                      const Data &gate, Data **weights, int count, float scale,
                      Data &ids, Data &scores, Data &output, Data &workspace, Data &shared);
}
