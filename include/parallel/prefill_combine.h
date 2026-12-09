#pragma once

#include <functional>

namespace fastllm {
// Produce one contiguous half of the local token rows. If peerHalf is present,
// add its already-rounded partial result before storing in destination.
// The caller keeps both local expert buffers alive through submission.
using TpPrefillCombine = std::function<void(int halfIndex, const void *peerHalf, void *destination)>;
}
