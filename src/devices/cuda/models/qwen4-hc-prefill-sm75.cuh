// Each CTA multiplies 64 tokens by four 32-channel stripes of the prepacked
// HC up projection. Keep logits in registers through normalization and mixing.
namespace qwen4_sm75 {
template<bool Q8>
__global__ __launch_bounds__(128, 2) void UpMix(
        const uint4 *low, const uint4 *packed, const float4 *residual,
        const float *scales, const float4 *weight, const float *table, ushort4 *output, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    // Traverse 8 x 8 CTA tiles for L2 reuse. A prefix hit or the final
    // prompt chunk can end anywhere inside the last group of eight tiles.
    const int base = (blockIdx.y / 8 * 8 + blockIdx.x / 8) * 64;
    if (base >= rows) return;
    const int stripe = blockIdx.y % 8 * 8 + blockIdx.x % 8;
    __shared__ uint4 a[4][64], b[4][128];
    unsigned acc[16][2] = {};
    #pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        // The packed format interleaves the four gates every four columns.
        uint4 av[2], bv[4];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = base + i * 32 + tid / 4;
            av[i] = low[(r < rows ? r : base) * 32 + k * 4 + tid % 4];
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int group = ((stripe * 4 + i) * 8 + k) * 32;
            if constexpr (Q8) {
                const auto *q = reinterpret_cast<const uint2 *>(packed + group * 2);
                const auto *scalesQ8 = reinterpret_cast<const half *>(packed + fastllm::qwen4::HcElements / sizeof(uint4));
                const half d = scalesQ8[group + lane];
                bv[i] = fastllm::qwen4::ExpandHcQ8(q[(warp / 2 * 32 + lane) * 2 + warp % 2], __half2half2(d));
            } else {
                bv[i] = packed[group * 4 + tid];
            }
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            a[tid % 4][(i * 32 + tid / 4) ^ (tid % 4 * 2)] = av[i];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            b[warp][(i * 32 + lane) ^ ((i * 32 + lane) >> 3 & 6)] = bv[i];
        __syncthreads();
        #pragma unroll
        for (int step = 0; step < 4; step += 2) {
            unsigned x[4];
            Load4<false>(x, &a[step + lane / 16][(warp * 16 + lane % 16) ^ ((step + lane / 16) * 2)]);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                unsigned w[4];
                // Map consecutive MMA pairs to four adjacent channels per lane.
                const int col = t % 2 * 16 + lane % 8 / 2 * 4 + (lane / 16) * 2 + lane % 2;
                const int index = col / 8 * 32 + col / 4 % 2 * 16 + t / 2 * 4 + col % 4;
                Load4<false>(w, &b[step + lane / 8 % 2][index ^ (index >> 3 & 6)]);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    auto &y = acc[2 * t + j];
                    #pragma unroll
                    for (int z = 0; z < 2; ++z)
                        asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
                                     "{%0,%1}, {%2,%3}, {%4}, {%0,%1};"
                                     : "+r"(y[0]), "+r"(y[1])
                                     : "r"(x[z * 2]), "r"(x[z * 2 + 1]), "r"(w[j * 2 + z]));
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int row = base + warp * 16 + lane / 4 + m * 8;
        if (row >= rows) continue;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int col = stripe * 8 + j * 4 + lane % 4;
            float4 sum = {};
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int offset = (g * 2 + j) * 2;
                const unsigned x = acc[offset][m], y = acc[offset + 1][m];
                const float4 v = Qwen4ReadMixInput<true>(residual, (row * 4 + g) * 512 + col,
                                                         scales, weight, row * 4 + g, g * 512 + col);
                sum.x = __fmaf_rn(v.x, Qwen4GateValue<Qwen4Gate::Arithmetic>(table, x), sum.x);
                sum.y = __fmaf_rn(v.y, Qwen4GateValue<Qwen4Gate::Arithmetic>(table, x >> 16), sum.y);
                sum.z = __fmaf_rn(v.z, Qwen4GateValue<Qwen4Gate::Arithmetic>(table, y), sum.z);
                sum.w = __fmaf_rn(v.w, Qwen4GateValue<Qwen4Gate::Arithmetic>(table, y >> 16), sum.w);
            }
            output[row * 512 + col] = make_ushort4(
                __half_as_ushort(__float2half_rz(sum.x * .25f)), __half_as_ushort(__float2half_rz(sum.y * .25f)),
                __half_as_ushort(__float2half_rz(sum.z * .25f)), __half_as_ushort(__float2half_rz(sum.w * .25f)));
        }
    }
#endif
}
}
