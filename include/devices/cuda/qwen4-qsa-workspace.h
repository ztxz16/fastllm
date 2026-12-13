#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#if defined(USE_CUDA) || defined(__CUDACC__)
extern "C" int FastllmCudaRuntimeArch();
#endif

namespace fastllm::qwen4 {
    inline constexpr int QsaScoreTileElements = (48 << 20) / sizeof(float);
    inline constexpr int QsaScoreTileElementsSm75 = (16 << 20) / sizeof(float);

    inline int QsaScoreTileLimit() {
#if defined(USE_CUDA) || defined(__CUDACC__)
        if (FastllmCudaRuntimeArch() == 75) return QsaScoreTileElementsSm75;
#endif
        return QsaScoreTileElements;
    }

    // Sparse attention can stage V at the aligned end of the float arena.
    // Its page plan grows from the other end and must never overwrite V.
    inline void *QsaValueTail(void *arena, size_t capacity, size_t bytes) {
        if (!arena || !bytes || bytes > capacity) return nullptr;
        return static_cast<uint8_t *>(arena) + ((capacity - bytes) & ~size_t(255));
    }

    inline bool QsaPlanFits(const void *plan, size_t bytes, const void *value) {
        return reinterpret_cast<uintptr_t>(value) - reinterpret_cast<uintptr_t>(plan) >= bytes;
    }

    inline int QsaScoreTileRows(int rows, int blocks) {
        int tile = std::min(rows, std::max(1, QsaScoreTileLimit() / blocks));
        if (tile >= 64 && tile < rows) {
            tile &= ~63;
        }
        return tile;
    }

    // Upper bound across chunks: scores peak on long contexts, while more
    // rows of selected blocks can fit in a tile on shorter contexts.
    inline int64_t QsaPrefillWorkspaceBound(int64_t maxRows, int context, int budget, int ratio,
                                             bool sharded = false) {
        if (maxRows <= 0 || context <= budget || budget <= 0 || ratio <= 0 || budget % ratio != 0) return 0;
        const int rows = static_cast<int>(std::min<int64_t>(maxRows, context));
        const int blocks = context / ratio, selected = budget / ratio;
        const int64_t scores = std::min<int64_t>(int64_t(rows) * blocks, std::max(QsaScoreTileLimit(), blocks));
        // Each TP rank assembles the selected IDs for all rows before expanding them.
        const int64_t candidates = int64_t(sharded ? rows : QsaScoreTileRows(rows, selected)) * selected;
        const int64_t indices = int64_t(rows) * (int64_t(budget) + ratio - 1);
        return scores * sizeof(float) + (candidates + indices) * sizeof(int32_t);
    }
}
