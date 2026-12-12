#pragma once
// Batched draft MLP down. Consume the canonical [8 E2M1 bytes,
// FP32 scale] format directly. BF16 weights round after scaling, exactly
// as in the two-kernel materialize + GEMM path.
#if !defined(USE_ROCM) && !defined(CUDA_NO_TENSOR_CORE)
namespace nvfp4_wide_sm120 {
__device__ __forceinline__ unsigned BfPair(unsigned byte, float scale) {
    unsigned lut = __byte_perm(0x3e3c3800u, 0x46444240u, byte & 0x77u);
    unsigned bits = __byte_perm(lut, 0u, 0x1404u) |
                    ((byte & 8u) << 12) | ((byte & 128u) << 24);
    half2 h;
    memcpy(&h, &bits, sizeof(h));
    const float2 x = __half22float2(h);
    const __nv_bfloat162 b = __floats2bfloat162_rn(x.x * scale, x.y * scale);
    memcpy(&bits, &b, sizeof(bits));
    return bits;
}

__global__ __launch_bounds__(256)
void Project(const __nv_bfloat16 * __restrict__ input, const unsigned * __restrict__ weight,
             __nv_bfloat16 * __restrict__ output, int rows, int width, int columns) {
#if __CUDA_ARCH__ == 1200
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rowBase = blockIdx.y * 16;
    rows = min(16, rows - rowBase);
    input += size_t(rowBase) * width;
    output += size_t(rowBase) * columns;
    const int ch = lane >> 2, seg = lane & 3;
    const int baseCol = blockIdx.x * 8;
    const int blocks = width / 16;
    const unsigned *w = weight + (size_t(baseCol + ch) * blocks + seg / 2) * 3;
    const uint4 *x = reinterpret_cast<const uint4 *>(input + size_t(ch) * width) + seg;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
#pragma unroll 4
    for (int i = warp; i < width / 32; i += 8) {
        const unsigned v = __ldg(w + i * 6 + (seg & 1));
        const float sc = __uint_as_float(__ldg(w + i * 6 + 2));
        const uint4 a = ch < rows ? __ldg(x + i * 4) : make_uint4(0,0,0,0);
        const uint4 a1 = ch + 8 < rows ? __ldg(x + width + i * 4) : make_uint4(0,0,0,0);
        const unsigned b[4] = { BfPair(v,sc), BfPair(v >> 8,sc),
                                BfPair(v >> 16,sc), BfPair(v >> 24,sc) };
#pragma unroll
        for (int j = 0; j < 2; j++) {
            asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3)
                : "r"(j ? a.z : a.x),"r"(j ? a1.z : a1.x),"r"(j ? a.w : a.y),"r"(j ? a1.w : a1.y),
                  "r"(b[j*2]),"r"(b[j*2+1]));
        }
    }
    __shared__ float partial[8][128];
    *reinterpret_cast<float2 *>(&partial[warp][lane * 2]) = make_float2(d0, d1);
    *reinterpret_cast<float2 *>(&partial[warp][lane * 2 + 64]) = make_float2(d2, d3);
    __syncthreads();
    const int idx = threadIdx.x;
    if (idx < rows * 8) {
        float sum = 0;
#pragma unroll
        for (int sp=0; sp<8; ++sp) sum += partial[sp][idx];
        output[(idx / 8) * columns + baseCol + idx % 8] = __float2bfloat16_rn(sum);
    }
#endif
}
static bool TryProject(const __nv_bfloat16 *input, const void *weight, __nv_bfloat16 *out,
                       int rows, int width, int columns) {
    if (rows < 1 || rows > 16 * 65535 || width != 6144 || columns != 2048 ||
        (reinterpret_cast<uintptr_t>(input) & 15) || FastllmCudaRuntimeArch() != 120)
        return false;
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, Project) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (attr.ptxVersion != 120) return false;
    Project<<<dim3(columns/8, (rows + 15) / 16), 256, 0, cudaStreamPerThread>>>(
        input, static_cast<const unsigned *>(weight), out, rows, width, columns);
    return true;
}
} // namespace nvfp4_wide_sm120
#endif
