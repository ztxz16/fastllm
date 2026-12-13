#pragma once
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace fastllm::mma16816 {
// Per-quad register order for a warp tile W[16,K] * X[8,K]^T.
// Each lane holds two adjacent tokens from each of two output channels.
__device__ __forceinline__ void mma(float *d, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                    unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
#endif
}

// Convert a quartet of E4M3 scales with the same two half roundings as the
// checkpoint unpacker. Input bytes are indexed by channel, in register order.
__device__ __forceinline__ half2 scales(unsigned b, half2 g) {
    unsigned bits = ((b & 255u) << 7) | ((b & 65280u) << 15);
    half2 t;
    memcpy(&t, &bits, 4);
    return __hmul2(__hmul2(t, g), __float2half2_rn(16384.0f));
}
template<int J>
__device__ __forceinline__ unsigned pair(unsigned v, half2 scale) {
    // NVFP4 signs and magnitudes are stored as even and odd nibbles.
    const unsigned w = v >> (J*4);
    unsigned bits = ((w << 12) & 0x80008000u) | ((w << 9) & 0x0e000e00u);
    half2 x;
    memcpy(&x,&bits,4);
    x = __hmul2(x,scale);
    memcpy(&bits,&x,4);
    return bits;
}
__device__ __forceinline__ void block(float *d, uint4 w, unsigned sv, half2 g, uint4 x) {
    half2 ab = scales(sv, g), cd = scales(sv>>16, g);
    half2 a = __low2half2(ab), b = __high2half2(ab), c = __low2half2(cd), e = __high2half2(cd);
    mma(d, pair<0>(w.x,a),pair<0>(w.y,b),pair<1>(w.x,a),pair<1>(w.y,b), x.x,x.y);
    mma(d+4,pair<0>(w.z,c),pair<0>(w.w,e),pair<1>(w.z,c),pair<1>(w.w,e), x.x,x.y);
    mma(d, pair<2>(w.x,a),pair<2>(w.y,b),pair<3>(w.x,a),pair<3>(w.y,b), x.z,x.w);
    mma(d+4,pair<2>(w.z,c),pair<2>(w.w,e),pair<3>(w.z,c),pair<3>(w.w,e), x.z,x.w);
}

// Four adjacent 8-channel tiles share the activation fragment. A K-group
// contains 32 weights per channel and two scales, like the original packet.
template<int K, int N, int Splits>
__device__ __forceinline__ void expert(float *acc, const uint8_t *base, int tile,
                                       const half *x, int split, int k=K, int n=N) {
    const int lane = threadIdx.x & 31;
    const int seg = lane & 3, row = lane >> 2;
    const size_t scaleOffset = size_t(n)*k/2;
    const float factor = __ldg(reinterpret_cast<const float*>(base+scaleOffset+scaleOffset/8)+tile);
    const half2 g = __float2half2_rn(factor*256.0f);
    const auto *words = reinterpret_cast<const uint4*>(base)+tile*k+lane;
    const auto *sc = reinterpret_cast<const unsigned*>(base+scaleOffset)+tile*(k/2)+row*2+(seg>>1);
#pragma unroll 4
    for(int pg=split; pg<k/32;pg+=Splits) {
        const uint4 w = __ldg(words + pg*32);
        const unsigned s = __ldg(sc + pg*16);
        uint4 a = x ? __ldg(reinterpret_cast<const uint4*>(x+pg*32)+seg) : make_uint4(0,0,0,0);
        block(acc,w,s,g,a);
    }
}

// Eight output channels per warp. Each lane consumes two pairs
// per K16 instruction. Store the lower half of the output fragment.
template<int Steps>
__device__ __forceinline__ void dot8(float *d,const uint4 *w,int stride,const half *x) {
    const int lane=threadIdx.x&31;
#pragma unroll 4
    for(int i=0;i<Steps;i++) {
        const uint4 u=__ldg(w+i*stride);
        const uint4 a=x ? __ldg(reinterpret_cast<const uint4*>(x+32*i)+(lane&3)) : make_uint4(0,0,0,0);
        mma(d,u.x,0,u.y,0,a.x,a.y);
        mma(d,u.z,0,u.w,0,a.z,a.w);
    }
}
} // namespace fastllm::mma16816
