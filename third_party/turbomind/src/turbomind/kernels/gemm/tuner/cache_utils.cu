// Copyright (c) OpenMMLab. All rights reserved.

#include "src/turbomind/utils/cuda_utils.h"
#include "src/turbomind/kernels/gemm/tuner/cache_utils.h"

namespace turbomind::gemm {

CacheFlushing::~CacheFlushing()
{
    if (buffer_) cudaFree(buffer_);
}

void CacheFlushing::flush(cudaStream_t stream)
{
    if (!buffer_) {
        int device{}, l2_size{};
        check_cuda_error(cudaGetDevice(&device));
        check_cuda_error(cudaDeviceGetAttribute(&l2_size, cudaDevAttrL2CacheSize, device));
        if (!l2_size) return;
        size_ = l2_size;
        check_cuda_error(cudaMalloc(&buffer_, size_));
    }
    check_cuda_error(cudaMemsetAsync(buffer_, 0, size_, stream));
}

}  // namespace turbomind::gemm
