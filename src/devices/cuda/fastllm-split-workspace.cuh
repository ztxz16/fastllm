#pragma once

#include "fastllm.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include <climits>

namespace fastllm {
    // One buffer per operator and forward (or captured graph). The final CTA
    // resets its counter, so only the first use needs a memset. Never relocate
    // graph inputs or borrow another model's in-flight split reductions.
    inline bool PrepareSplitWorkspace(Data &storage, size_t partialBytes, int groups, int *&counters) {
        const size_t bytes = partialBytes + size_t(groups) * sizeof(int);
        if (bytes > INT_MAX || groups <= 0) return false;
        const bool initialize = !storage.cudaData || storage.GetBytes() != bytes;
        if (initialize) {
            if (FastllmCudaGraphIsCapturingFast()) return false;
            if (storage.dataDevice != CUDA) storage.ToDevice(CUDA, {FastllmCudaGetDevice()}, false);
            storage.Resize({int(bytes)});
            storage.Allocate(false);
            if (!storage.cudaData) return false;
        }
        counters = reinterpret_cast<int *>(static_cast<uint8_t *>(storage.cudaData) + partialBytes);
        if (initialize) FastllmCudaMemset0AsyncCurrentThread(counters, size_t(groups) * sizeof(int));
        return true;
    }
}
