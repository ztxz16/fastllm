#pragma once
#include "magi.h"
#include <algorithm>

namespace fastllm::magi2 {
// The input is laid out in time, row, column order, followed by audio and text.
// Only complete video pages can be removed. Keep the remainder in both directions.
struct VideoBlocks {
    static constexpr int size = 128, localSort = 2048;
    int count = 0, keep = 0, width = 0, frame = 0, clean = 0;
    bool sage = false;
    bool active() const { return keep < count; }
    // Bound temporary storage across eight Q heads. A long query tile
    // still scores every K page, so its ranking is independent of tiling.
    int tile() const { return count <= localSort ? count : (1 << 20) / count; }
};

struct VideoSample {
    unsigned begin;
    float bias;
};

inline VideoBlocks videoBlocks(const Layout &l, const Options &o) {
    o.validateAttention();
    constexpr int page = VideoBlocks::size;
    int count = l.video() / page;
    if (o.videoKeep == 100)
        return {};
    int frame = l.width * l.height;
    int clean = o.image.empty() ? 0 : (frame + page - 1) / page;
    // Each query page plus a one-pixel halo touches at most three pages in
    // its own frame and four after shifting by a (possibly unaligned) frame.
    int keep = std::max(11 + clean, (o.videoKeep * count + 99) / 100);
    return {count, std::min(keep, count), l.width, frame, clean, o.sageAttention};
}
} // namespace fastllm::magi2
