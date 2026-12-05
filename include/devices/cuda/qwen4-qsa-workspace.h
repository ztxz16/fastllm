#pragma once

#include <algorithm>
#include <cstdint>

namespace fastllm::qwen4 {
    inline constexpr int QsaScoreTileElements = (8 << 20) / sizeof(float);

    inline int QsaScoreTileRows(int rows, int blocks) {
        return std::min(rows, std::max(1, QsaScoreTileElements / blocks));
    }

    // Upper bound across chunks: scores peak on long contexts, while more
    // rows of selected blocks can fit in a tile on shorter contexts.
    inline int64_t QsaPrefillWorkspaceBound(int64_t maxRows, int context, int budget, int ratio) {
        if (maxRows <= 0 || context <= budget || budget <= 0 || ratio <= 0 || budget % ratio != 0) return 0;
        const int rows = static_cast<int>(std::min<int64_t>(maxRows, context));
        const int blocks = context / ratio, selected = budget / ratio;
        const int64_t scores = std::min<int64_t>(int64_t(rows) * blocks, std::max(QsaScoreTileElements, blocks));
        const int64_t candidates = int64_t(QsaScoreTileRows(rows, selected)) * selected;
        const int64_t indices = int64_t(rows) * (int64_t(budget) + ratio - 1);
        return scores * sizeof(float) + (candidates + indices) * sizeof(int32_t);
    }
}
