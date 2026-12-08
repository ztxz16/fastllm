// SM120 archive INT8 hyper-connections. The tiled up projection is adapted from Basalt v0.7.0
// src/models/qwen4exp/prefill/kernels_body.inc. See third_party/basalt_i8 for MIT and Apache notices.
#include <array>
#include <cmath>
namespace fastllm {
namespace hc_prefill {
constexpr int HC = 4, N = 2048, D = 8192, LR = 256;
__device__ __forceinline__ float2 rv2(const float *p) { return *reinterpret_cast<const float2 *>(p); }
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ uint16_t hf(float x) { return __half_as_ushort(__float2half_rn(x)); }
constexpr int UM_BM = 128, UM_BD = 32, UM_BN = HC * UM_BD, UM_BK = 32, UM_ST = 3, UM_KT = LR / UM_BK;
constexpr int UM_SMEM = UM_ST * (UM_BM + UM_BN) * UM_BK * 2;
static_assert(LR % UM_BK == 0 && N % UM_BD == 0 && UM_KT >= UM_ST - 1, "gr_up_mix tiles");

__device__ __forceinline__ void um_cp16(void *smem, const void *gmem, bool valid) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void um_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void um_ldsm4(uint32_t (&r)[4], const void *smem) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sa));
}
// a tile row (UM_BK bf16) is four 16-byte chunks, the chunk index XORed with the row's bits 1-2 so that the eight rows
// of an ldmatrix read sit in distinct banks
__device__ __forceinline__ int um_at(int row, int chunk) { return row * UM_BK + ((chunk ^ ((row >> 1) & 3)) << 3); }

constexpr int UQ_KT = LR / 2 / UM_BK;
static_assert(LR % (2 * UM_BK) == 0 && UQ_KT >= UM_ST - 1, "gr_up_mix_q tiles");
__device__ __forceinline__ void uq_mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__global__ void __launch_bounds__(256, 2)
    gr_up_mix_q_kernel(const int8_t *__restrict__ lq, const float *__restrict__ ls, const int8_t *__restrict__ wq,
                       const float *__restrict__ rowScales, const float *__restrict__ R, const float *__restrict__ rs,
                       const float *__restrict__ w, float *__restrict__ mixed, uint16_t *__restrict__ mixed_h,
                       int64_t T) {
    extern __shared__ __align__(16) uint16_t um_smem[];
    constexpr int RW = LR / 2; // a row in 16-bit units
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp & 3, wn = warp >> 2; // a warp: 32 tokens x 16 columns d, all HC streams
    const int64_t t0 = (int64_t)blockIdx.y * UM_BM;
    const int d0 = (int)blockIdx.x * UM_BD;
    const uint16_t *a16 = reinterpret_cast<const uint16_t *>(lq);
    const uint16_t *w16 = reinterpret_cast<const uint16_t *>(wq);
    uint16_t *As = um_smem;
    uint16_t *Bs = um_smem + UM_ST * UM_BM * UM_BK;
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256, row = id >> 2, ch = id & 3;
            const bool ok = t0 + row < T;
            um_cp16(As + st * UM_BM * UM_BK + um_at(row, ch), a16 + (ok ? (t0 + row) * RW : 0) + kt * UM_BK + ch * 8,
                    ok);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int id = tid + i * 256, row = id >> 2, ch = id & 3;
            const int64_t wr = (int64_t)(row / UM_BD) * N + d0 + row % UM_BD;
            um_cp16(Bs + st * UM_BN * UM_BK + um_at(row, ch), w16 + wr * RW + kt * UM_BK + ch * 8, true);
        }
        um_commit();
    };
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int id = tid + i * 256;
        const int64_t t = t0 + (id >> 2);
        if (t < T)
            asm volatile("prefetch.global.L2 [%0];\n" ::"l"(R + t * D + (id & 3) * N + d0));
    }
    using Acc = int;
    Acc acc[2][HC][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int c = 0; c < HC; ++c)
#pragma unroll
            for (int db = 0; db < 2; ++db)
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    acc[mt][c][db][e] = 0;
#pragma unroll
    for (int s = 0; s < UM_ST - 1; ++s)
        load(s, s);
#pragma unroll 1
    for (int kt = 0; kt < UQ_KT; ++kt) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(UM_ST - 2));
        __syncthreads();
        if (kt + UM_ST - 1 < UQ_KT)
            load((kt + UM_ST - 1) % UM_ST, kt + UM_ST - 1);
        else
            um_commit();
        const uint16_t *a_s = As + (kt % UM_ST) * UM_BM * UM_BK;
        const uint16_t *b_s = Bs + (kt % UM_ST) * UM_BN * UM_BK;
#pragma unroll
        for (int kk = 0; kk < UM_BK / 16; ++kk) {
            uint32_t a[2][4], b[HC][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                um_ldsm4(a[mt], a_s + um_at(wm * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int c = 0; c < HC; ++c)
                um_ldsm4(b[c], b_s + um_at(c * UM_BD + wn * 16 + (lane & 7) + ((lane >> 4) << 3),
                                           kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int c = 0; c < HC; ++c)
#pragma unroll
                    for (int db = 0; db < 2; ++db)
                        uq_mma(acc[mt][c][db], a[mt], b[c][db * 2], b[c][db * 2 + 1]);
        }
    }
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + g;
            if (t >= T)
                continue;
            const float sa = ls[t];
            const float4 r4 = *reinterpret_cast<const float4 *>(rs + t * HC);
            const float rsc[HC] = {r4.x, r4.y, r4.z, r4.w};
#pragma unroll
            for (int db = 0; db < 2; ++db) {
                const int d = d0 + wn * 16 + db * 8 + 2 * q;
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    const float2 r = rv2(R + t * D + c * N + d);
                    const float2 wv = *reinterpret_cast<const float2 *>(w + c * N + d);
                    const float2 sw = *reinterpret_cast<const float2 *>(rowScales + c * N + d);
                    const float g0 = (float)acc[mt][c][db][rh * 2] * sa * sw.x;
                    const float g1 = (float)acc[mt][c][db][rh * 2 + 1] * sa * sw.y;
                    const float x0 = r.x * rsc[c] * wv.x, x1 = r.y * rsc[c] * wv.y;
                    s0 = fmaf(x0, sigm(g0), s0);
                    s1 = fmaf(x1, sigm(g1), s1);
                }
                s0 /= (float)HC;
                s1 /= (float)HC;
                const int64_t i = t * N + d;
                if (mixed)
                    *reinterpret_cast<float2 *>(mixed + i) = make_float2(s0, s1);
                if (mixed_h)
                    *reinterpret_cast<uint32_t *>(mixed_h + i) = (uint32_t)hf(s0) | ((uint32_t)hf(s1) << 16);
            }
        }
}
// Quantize the low-rank SiLU outputs to one INT8 scale per token.
__global__ void gr_silu_q_kernel(const float *__restrict__ lo, int8_t *__restrict__ lq, float *__restrict__ ls,
                                 int64_t T) {
    constexpr int PER = LR / 32;
    const int64_t t = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T)
        return;
    const int lane = threadIdx.x & 31;
    float v[PER];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        const float x = lo[t * LR + i * 32 + lane] / (float)HC;
        const float y = x / (1.0f + __expf(-x));
        v[i] = __half2float(__float2half_rn(y));
        amax = fmaxf(amax, fabsf(v[i]));
    }
    amax = basalt_i8::warp_amax(amax);
    const float inv = basalt_i8::row_inv(amax);
#pragma unroll
    for (int i = 0; i < PER; ++i)
        lq[t * LR + i * 32 + lane] = basalt_i8::code(v[i], inv);
    if (lane == 0)
        ls[t] = basalt_i8::row_scale(amax);
}

__device__ __forceinline__ float4 readHc4(const float *p) {
    return *reinterpret_cast<const float4 *>(p);
}
__device__ __forceinline__ float4 readHc4(const half *p) {
    const auto bits = *reinterpret_cast<const uint2 *>(p);
    return make_float4(__half2float(__ushort_as_half(uint16_t(bits.x))),
                       __half2float(__ushort_as_half(uint16_t(bits.x >> 16))),
                       __half2float(__ushort_as_half(uint16_t(bits.y))),
                       __half2float(__ushort_as_half(uint16_t(bits.y >> 16))));
}
template <class B>
__global__ void __launch_bounds__(1024, 1)
    ReadAndEncode(const float *input, const B *block, const float *previous, const float *affine,
                  const half *injectWeights, float eps, float *residual, float *scales, int8_t *outQ, float *outS,
                  float *injection) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, group = threadIdx.x / 256,
              col = (threadIdx.x % 256) * 8;
    const size_t row = size_t(blockIdx.x) * HC + group, start = row * N + col;
    __shared__ float norms[32], maxima[32], dots[HC][32];
    float value[8], sum = 0.0f;
    const float gate = previous[row];
#pragma unroll
    for (int h = 0; h < 2; h++) {
        float4 a = *reinterpret_cast<const float4 *>(input + start + 4 * h);
        const float v[4] = {a.x, a.y, a.z, a.w};
        float result[4];
        const float4 block4 = readHc4(block + size_t(blockIdx.x) * N + col + h * 4);
        const float bv[4] = {block4.x, block4.y, block4.z, block4.w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float b = bv[j];
            value[h * 4 + j] = result[j] = fmaf(b, gate, v[j]);
            sum = fmaf(value[h * 4 + j], value[h * 4 + j], sum);
        }
        *reinterpret_cast<float4 *>(residual + start + h * 4) = make_float4(result[0], result[1], result[2], result[3]);
    }
    for (int k = 16; k; k >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, k);
    if (!lane)
        norms[warp] = sum;
    __syncthreads();
    sum = lane < 8 ? norms[group * 8 + lane] : 0.f;
    for (int k = 16; k; k >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, k);
    const float rs = rsqrtf(sum / N + eps);
    if ((threadIdx.x % 256) == 0)
        scales[row] = rs;
    const int weightCol = group * N + col;
    float maxval = 0.f, sd[HC]{};
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const float4 w4 = readHc4(affine + weightCol + h * 4);
        const float weights[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float x = __half2float(__float2half_rz(value[h * 4 + j] * rs * weights[j]));
            value[h * 4 + j] = x;
            maxval = fmaxf(maxval, fabsf(x));
        }
    }
#pragma unroll
    for (int g = 0; g < HC; g++) {
        const auto vec = *reinterpret_cast<const uint4 *>(injectWeights + g * D + weightCol);
        const half *wh = reinterpret_cast<const half *>(&vec);
#pragma unroll
        for (int j = 0; j < 8; j++)
            sd[g] = fmaf(value[j], __half2float(wh[j]), sd[g]);
        for (int k = 16; k; k >>= 1)
            sd[g] += __shfl_xor_sync(0xffffffffu, sd[g], k);
        if (!lane)
            dots[g][warp] = sd[g];
    }
    maxval = basalt_i8::warp_amax(maxval);
    if (!lane)
        maxima[warp] = maxval;
    __syncthreads();
    if (warp < HC) {
        float d = dots[warp][lane];
        for (int k = 16; k; k >>= 1)
            d += __shfl_xor_sync(0xffffffffu, d, k);
        if (!lane)
            injection[size_t(blockIdx.x) * HC + warp] = 2.f / (1.f + expf(-__half2float(__float2half_rn(d)) / HC));
    }
    const float amax = basalt_i8::warp_amax(maxima[lane]), inv = basalt_i8::row_inv(amax);
    basalt_i8::codes4(outQ + start, value[0], value[1], value[2], value[3], inv);
    basalt_i8::codes4(outQ + start + 4, value[4], value[5], value[6], value[7], inv);
    if (threadIdx.x == 0)
        outS[blockIdx.x] = basalt_i8::row_scale(amax);
}

} // namespace hc_prefill

bool TryBasaltHcPrefill(const Data &input, const Data &block, const Data &previous, float eps, Data &residual,
                        Data &scales, const Data &affine, Data &down, Data &up, const Data &inject, Data &mix,
                        Data &injection) {
    using namespace hc_prefill;
    // The archive loader registers HC projections only when enabled for this model.
    if (!std::isfinite(eps) || eps < 0 || input.dims.empty() || input.dims.back() != D ||
        !registeredCount.load(std::memory_order_acquire))
        return false;
    const auto rows = input.Count(0) / D;
    if (rows < 256 || rows > 32768 || (mix.dataType != FLOAT32 && mix.dataType != FLOAT16) ||
        input.dataType != FLOAT32 || (block.dataType != FLOAT16 && block.dataType != FLOAT32) ||
        previous.dataType != FLOAT32 || previous.Count(0) != rows * HC || block.Count(0) != rows * N ||
        residual.dataType != FLOAT32 || affine.dataType != FLOAT32 || injection.dataType != FLOAT32 ||
        inject.dataType != FLOAT16 || residual.Count(0) != rows * D || affine.Count(0) != D ||
        mix.Count(0) != rows * N || injection.Count(0) != rows * HC || inject.Count(0) != HC * D ||
        down.dims != std::vector<int>{LR, D} || up.dims != std::vector<int>{D, LR} || FastllmCudaRuntimeArch() != 120 ||
        FastllmCudaGraphIsCapturingFast())
        return false;
    const int device = FastllmCudaGetDevice();
    for (const Data *item :
         std::array<const Data *, 8>{&input, &block, &previous, &residual, &affine, &inject, &mix, &injection})
        if (!denseOn(*item, device))
            return false;
    std::shared_ptr<DeviceCopy> w[2];
    auto stream = cudaStreamPerThread;
    {
        std::lock_guard<std::mutex> lock(projectionsMutex);
        int i = 0;
        for (Data *weight : {&down, &up}) {
            auto it = projections.find(weight);
            if (it == projections.end() || it->second.descriptor != weight->ggmlTensor || !weight->isModelWeight ||
                it->second.source.in != weight->dims[1] || it->second.source.out != weight->dims[0])
                return false;
            w[i] = load(it->second, device, stream);
            if (!w[i])
                return false;
            ++i;
        }
    }
    const size_t bytesA = (basalt_i8::plane_bytes(rows, D) + 255) & ~size_t(255),
                 bytesB = (basalt_i8::plane_bytes(rows, LR) + 255) & ~size_t(255);
    void *raw = nullptr;
    if (FastllmCudaTryMalloc(&raw, bytesA + bytesB + rows * LR * sizeof(float)) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS)
        return false;
    struct Scratch {
        void *p;
        ~Scratch() { FastllmCudaFree(p); }
    } scratch{raw};
    // Both activation planes must start on a tensor-core-aligned address for partial prompt tiles.
    auto *b = static_cast<char *>(raw) + bytesA;
    auto *low = reinterpret_cast<float *>(b + bytesB);
    auto *downCodes = static_cast<const int8_t *>(w[0]->data), *upCodes = static_cast<const int8_t *>(w[1]->data);
    basalt_i8::Segment segment{downCodes, LR, low, LR, reinterpret_cast<const float *>(downCodes + size_t(D) * LR),
                               nullptr};
    scales.dataType = FLOAT32;
    scales.UpdateUnitSize();
    scales.Resize({int(rows), HC});
    scales.dataDevice = CUDA;
    scales.dataDeviceIds = {device};
    scales.Allocate(false);
    auto encode = [&](auto *blockPtr) {
        ReadAndEncode<<<rows, 1024, 0, stream>>>(
            static_cast<const float *>(input.cudaData), blockPtr, static_cast<const float *>(previous.cudaData),
            static_cast<const float *>(affine.cudaData), static_cast<const half *>(inject.cudaData), eps,
            static_cast<float *>(residual.cudaData), static_cast<float *>(scales.cudaData), static_cast<int8_t *>(raw),
            basalt_i8::plane_scales(raw, rows, D), static_cast<float *>(injection.cudaData));
    };
    if (block.dataType == FLOAT16)
        encode(static_cast<const half *>(block.cudaData));
    else
        encode(static_cast<const float *>(block.cudaData));
    basalt_i8::gemm_segmented(&segment, 1, D, raw, rows, basalt_i8::Epilogue::Store, stream);
    auto *scale = basalt_i8::plane_scales(b, rows, LR);
    gr_silu_q_kernel<<<(rows + 7) / 8, 256, 0, stream>>>(low, reinterpret_cast<int8_t *>(b), scale, rows);
    const dim3 grid(N / UM_BD, (rows + UM_BM - 1) / UM_BM);
    gr_up_mix_q_kernel<<<grid, 256, UM_SMEM, stream>>>(
        reinterpret_cast<int8_t *>(b), scale, upCodes, reinterpret_cast<const float *>(upCodes + size_t(D) * LR),
        static_cast<const float *>(residual.cudaData), static_cast<const float *>(scales.cudaData),
        static_cast<const float *>(affine.cudaData), mix.dataType == FLOAT32 ? (float *)mix.cudaData : nullptr,
        mix.dataType == FLOAT16 ? (uint16_t *)mix.cudaData : nullptr, rows);
    if (cudaGetLastError() != cudaSuccess)
        throw std::runtime_error("HC INT8 prefill launch failed");
    return true;
}
} // namespace fastllm
