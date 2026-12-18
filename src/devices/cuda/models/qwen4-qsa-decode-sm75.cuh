// Each warp computes 16 selected keys against eight query heads with FP32
// accumulators. Keep the original split length, FP32 softmax and FP32 PV.
template<class Batch>
__global__ __launch_bounds__(128, 3) void AttentionFp8Sm75(
        Batch batch, Geometry g, const half *query, const int32_t *indices,
        float *partials, int firstRow) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750 && !defined(CUDA_NO_TENSOR_CORE)
    constexpr int D = 256, H = 8, Chunk = 64;
    const int row = firstRow + blockIdx.y, head = blockIdx.z;
    const auto &r = batch.Find(row);
    const int token = row - r.start, length = r.meta[0] + token + 1;
    const int width = g.budget + g.ratio - 1, start = blockIdx.x * Chunk;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    float *out = partials + ((uint64_t(row) * gridDim.x + blockIdx.x) * g.heads + head * H) * (D + 2);
    if (start >= length || (r.valid && token >= *r.valid)) {
        WriteEmptyPartials<D>(out, H);
        return;
    }
    __shared__ const uint8_t *keys[Chunk], *values[Chunk];
    __shared__ float scores[H][Chunk + 1], weights[Chunk][H];
    if (tid < Chunk) {
        const int id = start + tid < width ? indices[uint64_t(row) * width + start + tid] : -1;
        const bool live = id >= 0 && id < length;
        keys[tid] = live ? r.address.Read(false, reinterpret_cast<const uint8_t *>(r.key),
                                         head, id, r.keyStride) : nullptr;
        values[tid] = live ? r.address.Read(true, reinterpret_cast<const uint8_t *>(r.value),
                                           head, id, r.valueStride) : nullptr;
    }
    __syncthreads();
    const int cell = warp * 16 + lane / 4, offset = (lane % 4) * 8;
    const half *q = query + (uint64_t(row) * g.heads + head * H + lane / 4) * D;
    const auto *k0 = keys[cell], *k1 = keys[cell + 8];
    // A strided cache may have an unaligned base or pitch, including on graph replay.
    auto loadKey = [](const uint8_t *p, int j) {
        if (!p) return uint4{};
        uint2 raw;
        if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0) {
            raw = *reinterpret_cast<const uint2 *>(p + j);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) reinterpret_cast<uint8_t *>(&raw)[i] = p[j + i];
        }
        return Qwen4Fp8Unpack8<true>(raw);
    };
    float dot[4] = {};
#pragma unroll
    for (int j = offset; j < D; j += 32) {
        const uint4 a = loadKey(k0, j), b = loadKey(k1, j);
        const uint4 v = *reinterpret_cast<const uint4 *>(q + j);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                         "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                         : "+f"(dot[0]), "+f"(dot[1]), "+f"(dot[2]), "+f"(dot[3])
                         : "r"(reinterpret_cast<const unsigned *>(&a)[i]),
                           "r"(reinterpret_cast<const unsigned *>(&b)[i]),
                           "r"(reinterpret_cast<const unsigned *>(&v)[i]));
        }
    }
    // The unpacked keys are divided by 256. Restore that scale and apply 1/sqrt(D).
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = cell + i / 2 * 8;
        scores[lane % 4 * 2 + i % 2][c] = keys[c] ? dot[i] * 16.f : -FLT_MAX;
    }
    __syncthreads();
#pragma unroll
    for (int h = warp; h < H; h += 4) {
        const float a = scores[h][lane], b = scores[h][lane + 32];
        const float m = Max(fmaxf(a, b));
        const float p0 = a == -FLT_MAX ? 0.f : __expf(a - m);
        const float p1 = b == -FLT_MAX ? 0.f : __expf(b - m);
        weights[lane][h] = p0;
        weights[lane + 32][h] = p1;
        const float sum = Sum(p0 + p1);
        if (!lane) {
            out[h * (D + 2) + D] = m;
            out[h * (D + 2) + D + 1] = sum;
        }
    }
    __syncthreads();
    float2 acc[H] = {};
#pragma unroll 8
    for (int c = 0; c < Chunk; ++c) {
        const uint8_t *v = values[c];
        const unsigned bits = v ? unsigned(v[2 * tid]) | (unsigned(v[2 * tid + 1]) << 8) : 0;
        const unsigned p = Qwen4Fp8Pair<true>(bits);
        const float2 x = __half22float2(__halves2half2(__ushort_as_half(p), __ushort_as_half(p >> 16)));
#pragma unroll
        for (int h = 0; h < H; ++h) {
            acc[h].x = fmaf(x.x, weights[c][h], acc[h].x);
            acc[h].y = fmaf(x.y, weights[c][h], acc[h].y);
        }
    }
#pragma unroll
    for (int h = 0; h < H; ++h)
        reinterpret_cast<float2 *>(out + h * (D + 2))[tid] = make_float2(acc[h].x * 256.f, acc[h].y * 256.f);
#endif
}
