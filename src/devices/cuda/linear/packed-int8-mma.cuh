#pragma once

namespace fastllm::cuda::packed {
__device__ __forceinline__ int signedDot4(int a, int b, int sum) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, sum);
#else
    for (int j = 0; j < 32; j += 8) sum += int(int8_t(a >> j)) * int8_t(b >> j);
    return sum;
#endif
}

// A and B hold four consecutive signed bytes per lane of m8n8k16.
// The same fragment is used by W8A8 and by unpacked W4A8.
#if __CUDA_ARCH__ >= 750
__device__ __forceinline__ void mmaInt8(int &lo, int &hi, unsigned a, unsigned b) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1},{%2},{%3},{%0,%1};"
        : "+r"(lo), "+r"(hi) : "r"(a), "r"(b));
}
#else
// Keep the compatibility path out of the unrolled Tensor Core tiles.
static __device__ __noinline__ void mmaInt8(int &lo, int &hi, unsigned a, unsigned b) {
    // A binary with only compute_70 PTX can also run on a newer device.
    // In that case the runtime dispatch may still select the tiled path.
    const int lane = threadIdx.x % 32;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int x = __shfl_sync(0xffffffff, int(a), (lane / 4) * 4 + p);
        const int y = __shfl_sync(0xffffffff, int(b), (lane % 4) * 8 + p);
        const int z = __shfl_sync(0xffffffff, int(b), (lane % 4) * 8 + p + 4);
        lo = signedDot4(x, y, lo);
        hi = signedDot4(x, z, hi);
    }
}
#endif
} // namespace fastllm::cuda::packed
