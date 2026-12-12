// Copyright (c) OpenMMLab. All rights reserved.

#pragma once

#include <cstdint>

namespace turbomind::gemm {

class CacheFlushing {
public:
    CacheFlushing() = default;
    ~CacheFlushing();
    CacheFlushing(const CacheFlushing&) = delete;
    CacheFlushing& operator=(const CacheFlushing&) = delete;
    void flush(cudaStream_t stream = {});

private:
    uint32_t* buffer_{};
    size_t    size_{};
};

}  // namespace turbomind::gemm
