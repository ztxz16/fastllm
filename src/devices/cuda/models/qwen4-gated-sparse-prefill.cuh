namespace qwen4_prefill {
constexpr int Dim = 256, Warps = 16;

__device__ __forceinline__ void Mma(float *c, const unsigned *a, const unsigned *b) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

// One CTA owns one query row and one KV head. Scores become normalized FP16
// probabilities in shared memory before PV, as in the separate CUDA operators.
__global__ void PagedGated(const half *query, const half *key, const half *value,
        const int *indices, const half *gate, half *output, int rows, int heads, int groups,
        int length, int width, float scale, Qwen4CacheAddress address) {
#if __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) char storage[];
    const int row = blockIdx.x, kvHead = blockIdx.y, firstHead = kvHead * groups;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, group = lane / 4, pair = (lane % 4) * 2;
    const int pitch = (width + 15) / 16 * 16;
    half *scores = reinterpret_cast<half *>(storage);
    int *valueRows = reinterpret_cast<int *>(scores + groups * pitch);
    const int *selected = indices + uint64_t(row) * width;
    for (int col = threadIdx.x; col < pitch; col += blockDim.x) {
        const int token = col < width ? selected[col] : -1;
        valueRows[col] = unsigned(token) < unsigned(length)
            ? address.valuePages[token / address.pageLen] * address.pageLen + token % address.pageLen : -1;
    }
    unsigned q[Dim / 16][4];
#pragma unroll
    for (int d = 0; d < Dim / 16; ++d) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int h = group + (i % 2) * 8;
            q[d][i] = h < groups ? *reinterpret_cast<const unsigned *>(query +
                (uint64_t(firstHead + h) * rows + row) * Dim + d * 16 + pair + (i / 2) * 8) : 0;
        }
    }
    for (int tile = warp; tile < pitch / 16; tile += Warps) {
        const int col = tile * 16 + lane;
        const int token = lane < 16 && col < width ? selected[col] : -1;
        const bool valid = unsigned(token) < unsigned(length);
        const unsigned mask = __ballot_sync(0xffffffff, valid);
        const int physical = valid
            ? address.keyPages[token / address.pageLen] * address.pageLen + token % address.pageLen : 0;
        float dot[2][4] = {};
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int slot = group + n * 8, k = __shfl_sync(0xffffffff, physical, slot);
            const half *p = key + (uint64_t(k) * address.heads + kvHead) * Dim + pair;
#pragma unroll
            for (int d = 0; d < Dim / 16; ++d) {
                unsigned b[2] = {};
                if (mask & (1u << slot)) {
                    b[0] = *reinterpret_cast<const unsigned *>(p + d * 16);
                    b[1] = *reinterpret_cast<const unsigned *>(p + d * 16 + 8);
                }
                Mma(dot[n], q[d], b);
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int localHead = group + h * 8;
            if (localHead >= groups) continue;
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int slot = n * 8 + pair, col0 = tile * 16 + slot;
                const half2 s = __floats2half2_rn(
                    mask & (1u << slot) ? dot[n][2*h] * scale : (col0 < width ? -10000.f : -INFINITY),
                    mask & (2u << slot) ? dot[n][2*h+1] * scale : (col0+1 < width ? -10000.f : -INFINITY));
                *reinterpret_cast<half2 *>(scores + localHead * pitch + col0) = s;
            }
        }
    }
    __syncthreads();
    // Eight virtual lanes per physical lane reproduce the 256-thread softmax
    // reduction tree, including the original accumulator and rounding order.
    for (int h = warp; h < groups; h += Warps) {
        half *p = scores + h * pitch;
        float high = -1e10f;
        for (int col = lane; col < pitch; col += 32) high = fmaxf(high, float(p[col]));
        for (int d = 16; d; d /= 2) high = fmaxf(high, __shfl_xor_sync(0xffffffff, high, d));
        float sum[8] = {};
        for (int col = lane; col < pitch; col += 256) {
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (col + 32*i < pitch) sum[i] += expf(float(p[col + 32*i]) - high);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) sum[i] += sum[i+4];
        sum[0] += sum[2];
        sum[1] += sum[3];
        float total = sum[0] + sum[1];
        for (int d = 16; d; d /= 2) total += __shfl_down_sync(0xffffffff, total, d);
        total = __shfl_sync(0xffffffff, total, 0);
        const float inverse = 1.0 / (fabsf(total) < 1e-6f ? 0.0001f : total);
        for (int col = lane; col < pitch; col += 32)
            p[col] = __float2half_rn(expf(float(p[col]) - high) * inverse);
    }
    __syncthreads();
    constexpr int cols = Dim / Warps;
    const int offset = warp * cols + pair;
    float acc[cols / 8][4] = {};
    for (int k = 0; k < pitch; k += 16) {
        unsigned a[4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int h = group + i % 2 * 8;
            if (h < groups) a[i] = *reinterpret_cast<const unsigned *>(scores + h * pitch + k + i / 2 * 8 + pair);
        }
        const int v0 = valueRows[k + group], v1 = valueRows[k + group + 8];
#pragma unroll
        for (int n = 0; n < cols / 8; ++n) {
            unsigned b[2] = {};
            if (v0 >= 0) b[0] = *reinterpret_cast<const unsigned *>(value + (uint64_t(v0)*address.heads + kvHead)*Dim + offset + n*8);
            if (v1 >= 0) b[1] = *reinterpret_cast<const unsigned *>(value + (uint64_t(v1)*address.heads + kvHead)*Dim + offset + n*8);
            asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(b[0]) : "r"(b[0]));
            asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(b[1]) : "r"(b[1]));
            Mma(acc[n], a, b);
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int localHead = group + h * 8;
        if (localHead >= groups) continue;
        const uint64_t base = (uint64_t(row) * heads + firstHead + localHead) * Dim + offset;
#pragma unroll
        for (int n = 0; n < cols / 8; ++n) {
            const uint64_t dst = base + n * 8;
            const half2 g = *reinterpret_cast<const half2 *>(gate + dst);
            *reinterpret_cast<half2 *>(output + dst) = __halves2half2(
                Qwen4AttentionGate(__float2half_rn(acc[n][2*h]), __low2half(g)),
                Qwen4AttentionGate(__float2half_rn(acc[n][2*h+1]), __high2half(g)));
        }
    }
#endif
}
} // namespace qwen4_prefill
