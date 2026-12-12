#pragma once

__device__ __forceinline__ void FastllmSharedMmaM16N8K16(
        float &d0, float &d1, float &d2, float &d3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a2), "r"(a3), "r"(b1));
#endif
}

template <int Warps, int RowTiles>
__device__ __forceinline__ void Qwen4SharedDownTile(
        const half * __restrict__ input,
        const half * __restrict__ weight,
        float * __restrict__ output,
        const float * __restrict__ gateBuf,
        int rows, int M, int K, int tile, int lane, int warp) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ float red[Warps][RowTiles][4][32];
    const int ctaOut = tile * 16;
    const int row0 = lane >> 2;
    const int row1 = row0 + 8;
    const int kWord = lane & 3;
    const uint32_t *w0Base = reinterpret_cast<const uint32_t *>(weight + size_t(ctaOut + row0) * M);
    const uint32_t *w1Base = reinterpret_cast<const uint32_t *>(weight + size_t(ctaOut + row1) * M);

    float d0[RowTiles], d1[RowTiles], d2[RowTiles], d3[RowTiles];
#pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt) d0[rt] = d1[rt] = d2[rt] = d3[rt] = 0.f;

    for (int k = warp * 16; k < M; k += Warps * 16) {
        const int kw = k >> 1;
        const uint32_t a0 = __ldg(w0Base + kw + kWord);
        const uint32_t a2 = __ldg(w0Base + kw + 4 + kWord);
        const uint32_t a1 = __ldg(w1Base + kw + kWord);
        const uint32_t a3 = __ldg(w1Base + kw + 4 + kWord);
#pragma unroll
        for (int rt = 0; rt < RowTiles; ++rt) {
            const int rIn = rt * 8 + row0;
            uint32_t b0 = 0u, b1 = 0u;
            if (rIn < rows) {
                const uint32_t *inP = reinterpret_cast<const uint32_t *>(input + size_t(rIn) * M + k);
                b0 = __ldg(inP + kWord);
                b1 = __ldg(inP + 4 + kWord);
            }
            FastllmSharedMmaM16N8K16(d0[rt], d1[rt], d2[rt], d3[rt], a0, a1, a2, a3, b0, b1);
        }
    }

#pragma unroll
    for (int rt = 0; rt < RowTiles; ++rt) {
        red[warp][rt][0][lane] = d0[rt];
        red[warp][rt][1][lane] = d1[rt];
        red[warp][rt][2][lane] = d2[rt];
        red[warp][rt][3][lane] = d3[rt];
    }
    __syncthreads();

    if (warp < 4) {
        const int el = warp;
        const int outCol = ctaOut + (lane >> 2) + (el >= 2 ? 8 : 0);
        const int jOff = (lane & 3) * 2 + (el & 1);
#pragma unroll
        for (int rt = 0; rt < RowTiles; ++rt) {
            const int r = rt * 8 + jOff;
            if (r < rows) {
                float tot = red[0][rt][el][lane];
#pragma unroll
                for (int w = 1; w < Warps; ++w) tot += red[w][rt][el][lane];
                const float g = gateBuf[r];
                output[size_t(r) * K + outCol] = tot * (1.f / (1.f + __expf(-g)));
            }
        }
    }
#endif
}
