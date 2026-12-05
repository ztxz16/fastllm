#pragma once

// Physical token slot for a row of a concatenated, variable-length batch.
static __device__ __forceinline__ int64_t FastllmPackedPageSlot(
        const FastllmPackedPageTable &pages, int token) {
    int left = 0, right = pages.batch;
    while (left + 1 < right) {
        int mid = left + (right - left) / 2;
        if (token < pages.qSizes[mid]) right = mid;
        else left = mid;
    }
    int pos = pages.baseTokenLens[left] + (token - pages.qSizes[left]);
    int page = pages.pageIndices[pages.pageSizes[left] + pos / pages.pageLen];
    return int64_t(page) * pages.pageLen + pos % pages.pageLen;
}
