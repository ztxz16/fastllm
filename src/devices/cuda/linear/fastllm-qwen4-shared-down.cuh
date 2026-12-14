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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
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

// SM75 128B-coalesced 32-column tile (64 CTAs x 256 threads for K=2048, M=512, rows=1..8).
// Eliminates the 2-wave tail of 128-CTA SharedDown when fused into KBatchPrepareSoaKernel.
__device__ __forceinline__ void Qwen4SharedDownTile32Sm75(
        const half * __restrict__ input,
        const half * __restrict__ weight,
        float * __restrict__ output,
        const float * __restrict__ gateBuf,
        int rows, int tile32, int tid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int colBase = tile32 * 32;
    const int warp = tid >> 5;           // 0..7
    const int lane = tid & 31;
    const int half32 = warp >> 2;        // 0 or 1 -> 16 cols each
    const int kWarp = warp & 3;          // 0..3 -> 128 K each (2 steps of 64)
    const int kBase = kWarp * 128;

    __shared__ __align__(16) half sA[8][520];     // 8,320 B
    __shared__ __align__(16) half sW[8][16][72];  // 18,432 B
    __shared__ float sRed[2][4][8][16];           // 4,096 B

    for (int idx = tid; idx < 8 * 64; idx += 256) {
        const int r = idx >> 6, c8 = idx & 63;
        *reinterpret_cast<uint4 *>(&sA[r][c8 * 8]) =
            (r < rows) ? __ldg(reinterpret_cast<const uint4 *>(input + size_t(r) * 512u) + c8)
                       : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    const int rowBase = colBase + half32 * 16;
    const int lr4 = lane >> 3, lc8 = lane & 7;
    const uint4 *wp0 = reinterpret_cast<const uint4 *>(weight + size_t(rowBase + lr4 +  0) * 512u + kBase) + lc8;
    const uint4 *wp1 = reinterpret_cast<const uint4 *>(weight + size_t(rowBase + lr4 +  4) * 512u + kBase) + lc8;
    const uint4 *wp2 = reinterpret_cast<const uint4 *>(weight + size_t(rowBase + lr4 +  8) * 512u + kBase) + lc8;
    const uint4 *wp3 = reinterpret_cast<const uint4 *>(weight + size_t(rowBase + lr4 + 12) * 512u + kBase) + lc8;

    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    uint4 p0 = __ldcs(wp0), p1 = __ldcs(wp1), p2 = __ldcs(wp2), p3 = __ldcs(wp3);
    const int aRow = lane & 15, aCol = (lane >> 4) * 8;
    const int bRow = lane & 7, bCol = ((lane >> 3) & 1) * 8;

#pragma unroll
    for (int step = 0; step < 2; ++step) {
        *reinterpret_cast<uint4 *>(&sW[warp][lr4 +  0][lc8 * 8]) = p0;
        *reinterpret_cast<uint4 *>(&sW[warp][lr4 +  4][lc8 * 8]) = p1;
        *reinterpret_cast<uint4 *>(&sW[warp][lr4 +  8][lc8 * 8]) = p2;
        *reinterpret_cast<uint4 *>(&sW[warp][lr4 + 12][lc8 * 8]) = p3;
        __syncwarp();
        if (step == 0) {
            p0 = __ldcs(wp0 + 8); p1 = __ldcs(wp1 + 8);
            p2 = __ldcs(wp2 + 8); p3 = __ldcs(wp3 + 8);
        }
#pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            uint32_t a0, a1, a2, a3, b0, b1;
            const uint32_t aAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sW[warp][aRow][kh * 16 + aCol]));
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aAddr));
            const uint32_t bAddr = static_cast<uint32_t>(__cvta_generic_to_shared(&sA[bRow][kBase + step * 64 + kh * 16 + bCol]));
            asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0), "=r"(b1) : "r"(bAddr));
            FastllmSharedMmaM16N8K16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncwarp();
    }
    const int m0 = lane >> 2, m1 = m0 + 8, n0 = (lane & 3) * 2, n1 = n0 + 1;
    sRed[half32][kWarp][n0][m0] = d0; sRed[half32][kWarp][n1][m0] = d1;
    sRed[half32][kWarp][n0][m1] = d2; sRed[half32][kWarp][n1][m1] = d3;
    __syncthreads();
    if (tid < rows * 32) {
        const int r = tid >> 5, c = tid & 31;
        const int h = c >> 4, m = c & 15;
        const float sum = (sRed[h][0][r][m] + sRed[h][1][r][m]) + (sRed[h][2][r][m] + sRed[h][3][r][m]);
        const float g = gateBuf[r];
        output[size_t(r) * 2048u + colBase + c] = sum * (1.f / (1.f + __expf(-g)));
    }
#endif
}

// SM75 zero-SMEM 128B-coalesced subwarp SharedDown (64 CTAs x 256 threads = 32 subwarps of 8T,
// K=512, N=2048, rows=1..8). Uses 0 bytes SMEM and 0 barriers, pipelined __ldcs uint4 weight reads,
// and exact FP32 FMA accumulation. Beats Tile32Sm75 across all rows=1..8 on cold L2.
template <int ROWS>
__device__ __forceinline__ void Qwen4SharedDownSubwarp64Sm75(
        const half * __restrict__ input,
        const half * __restrict__ weight,
        float * __restrict__ output,
        const float * __restrict__ gateBuf,
        int tile32, int tid) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int sub = tid >> 3;      // 0..31 -> 32 output cols
    const int slane = tid & 7;     // 0..7  -> 64 K elements per lane (8 x uint4, 128B coalesced)
    const int outCol = tile32 * 32 + sub;
    const uint4 *wp = reinterpret_cast<const uint4 *>(weight + size_t(outCol) * 512u) + slane;

    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;

    uint4 wCur = __ldcs(wp);
#pragma unroll 1
    for (int it = 0; it < 8; ++it) {
        uint4 wNxt;
        if (it + 1 < 8) wNxt = __ldcs(wp + (it + 1) * 8);
        const half2 *wh = reinterpret_cast<const half2 *>(&wCur);
        const float2 w0 = __half22float2(wh[0]);
        const float2 w1 = __half22float2(wh[1]);
        const float2 w2 = __half22float2(wh[2]);
        const float2 w3 = __half22float2(wh[3]);
        const int kVec = it * 8 + slane;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const uint4 av = __ldg(reinterpret_cast<const uint4 *>(input + size_t(r) * 512u) + kVec);
            const half2 *ah = reinterpret_cast<const half2 *>(&av);
            const float2 a0 = __half22float2(ah[0]);
            const float2 a1 = __half22float2(ah[1]);
            const float2 a2 = __half22float2(ah[2]);
            const float2 a3 = __half22float2(ah[3]);
            acc[r] = fmaf(a0.x, w0.x, acc[r]); acc[r] = fmaf(a0.y, w0.y, acc[r]);
            acc[r] = fmaf(a1.x, w1.x, acc[r]); acc[r] = fmaf(a1.y, w1.y, acc[r]);
            acc[r] = fmaf(a2.x, w2.x, acc[r]); acc[r] = fmaf(a2.y, w2.y, acc[r]);
            acc[r] = fmaf(a3.x, w3.x, acc[r]); acc[r] = fmaf(a3.y, w3.y, acc[r]);
        }
        if (it + 1 < 8) wCur = wNxt;
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float v = acc[r];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (slane == 0) {
            const float g = __ldg(gateBuf + r);
            output[size_t(r) * 2048u + outCol] = v * (1.0f / (1.0f + __expf(-g)));
        }
    }
#endif
}
