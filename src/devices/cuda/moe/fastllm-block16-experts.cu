#include "fastllm-block16-experts.cuh"
#include "devices/cuda/fastllm-kernel-benchmark.cuh"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#if !defined(CUDA_NO_TENSOR_CORE) && CUDART_VERSION >= 12080
#include <cuda_fp8.h>
#endif

namespace fastllm::cuda::block16 {
namespace {
struct Packed {
    unsigned *codes;
    unsigned char *scales;
    float *row;
};

#if !defined(CUDA_NO_TENSOR_CORE) && CUDART_VERSION >= 12080
__device__ float warpMax(float x) {
    for (int d = 16; d; d /= 2)
        x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, d));
    return x;
}
template <bool Gate> __device__ float inputValue(const half *x, int row, int col, int width, float limit) {
    if constexpr (!Gate)
        return __half2float(x[size_t(row) * width + col]);
    const half *pair = x + size_t(row) * 2 * width + col;
    float a = __half2float(pair[0]), b = __half2float(pair[width]);
    if (limit > 0) {
        a = fminf(a, limit);
        b = fminf(fmaxf(b, -limit), limit);
    }
    return __half2float(__float2half_rn(a / (1.f + expf(-a)) * b));
}
// Store the four K values of each FP8 MMA lane consecutively in Marlin's K permutation.
template <bool Eight, bool Gate>
__device__ void quantizeRow(const void *input, Packed out, int width, float limit, bool floatInput = false) {
#if __CUDA_ARCH__ >= 1200
    const int row = blockIdx.x, tid = threadIdx.x, groups = width / 16;
    extern __shared__ float values[];
    __shared__ float peaks[8];
    float peak = 0;
    for (int col = tid; col < width; col += blockDim.x) {
        const float x =
            (!Gate && floatInput)
                ? __half2float(__float2half_rz(static_cast<const float *>(input)[size_t(row) * width + col]))
                : inputValue<Gate>(static_cast<const half *>(input), row, col, width, limit);
        values[col] = x;
        peak = fmaxf(peak, fabsf(x));
    }
    peak = warpMax(peak);
    if (!(tid % 32))
        peaks[tid / 32] = peak;
    __syncthreads();
    const int nWarps = blockDim.x >> 5;
    float maxPeak = peaks[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        if (w < nWarps) maxPeak = fmaxf(maxPeak, peaks[w]);
    }
    const float outer = maxPeak / (Eight ? 448.f : 1536.f);
    if (!tid)
        out.row[row] = outer;
    const float inv = outer > 0 ? 1.f / outer : 0.f;
    for (int i = tid; i < (Eight ? width / 4 : width / 8); i += blockDim.x) {
        unsigned word = 0;
        if constexpr (Eight) {
            const int col = (i / 4) * 16 + (i % 4) * 2;
            const float *x = values + col;
            unsigned short lo, hi;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;" : "=h"(lo) : "f"(x[0] * inv), "f"(x[8] * inv));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;" : "=h"(hi) : "f"(x[1] * inv), "f"(x[9] * inv));
            word = unsigned(lo) | (unsigned(hi) << 16);
        } else {
            const int col = i * 8;
            float m = 0;
            for (int j = 0; j < 8; ++j)
                m = fmaxf(m, fabsf(values[col + j]));
            m = fmaxf(m, __shfl_xor_sync(__activemask(), m, 1));
            __nv_fp8_e4m3 scale(fminf(448.f, m * inv / 6.f));
            const float mul = scale.__x ? inv / float(scale) : 0.f;
            if (!(i & 1))
                out.scales[size_t(row) * groups + i / 2] = scale.__x;
            for (int j = 0; j < 8; j += 2) {
                unsigned pair;
                asm("{.reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p,%2,%1; cvt.u32.u8 %0,p;}"
                    : "=r"(pair)
                    : "f"(values[col + j] * mul), "f"(values[col + j + 1] * mul));
                word |= pair << (4 * j);
            }
        }
        out.codes[size_t(row) * (Eight ? width / 4 : width / 8) + i] = word;
    }
#endif
}
template <bool Eight, bool Gate>
__global__ void quantize(const void *input, Packed out, int width, float limit, const int *ids, int experts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaGridDependencySynchronize();
    // Launch dependent down-projection CTAs immediately so they prefetch down weights into L2
    // while quantize computes SwiGLU + activation quantization. Their cudaGridDependencySynchronize()
    // still waits for all quantize CTAs to exit and flush writes.
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    if (unsigned(ids[blockIdx.x]) < unsigned(experts))
        quantizeRow<Eight, Gate>(input, out, width, limit);
}
template <bool Eight>
__global__ void prepare(const void *input, Packed q, int width, bool fp32, const int *ids, Routes r) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaGridDependencySynchronize();
#endif
    if (blockIdx.x < unsigned(r.rows)) {
        quantizeRow<Eight, false>(input, q, width, 0.f, fp32);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    const int tid = threadIdx.x, nThreads = blockDim.x, warp = tid >> 5, lane = tid & 31, total = r.rows * r.top;
    extern __shared__ float values[];
    auto *counts = reinterpret_cast<int *>(values), *rank = counts + r.expertCount;
    __shared__ int prefix[8], offset;
    if (!tid)
        offset = 0;
    for (int e = tid; e < r.expertCount; e += nThreads)
        counts[e] = 0;
    __syncthreads();
    for (int i = tid; i < total; i += nThreads) {
        const int e = ids[i];
        if (unsigned(e) < unsigned(r.expertCount))
            rank[i] = atomicAdd(counts + e, 1);
    }
    __syncthreads();
    for (int first = 0; first < r.expertCount; first += nThreads) {
        const int e = first + tid, count = e < r.expertCount ? counts[e] : 0, padded = (count + 7) & ~7;
        int v = padded;
#pragma unroll
        for (int d = 1; d <= 16; d *= 2) {
            int n = __shfl_up_sync(0xffffffff, v, d);
            if (lane >= d)
                v += n;
        }
        // Every warp must read the current tile base before the last warp advances it.
        int start = offset + v - padded;
        if (lane == 31)
            prefix[warp] = v;
        __syncthreads();
        for (int w = 0; w < warp; ++w)
            start += prefix[w];
        if (tid == nThreads - 1)
            offset = start + padded;
        if (e < r.expertCount) {
            counts[e] = start;
            for (int j = count; j < padded; ++j)
                r.sorted[start + j] = total;
            for (int j = 0; j < count; j += 8)
                r.experts[(start + j) / 8] = e;
        }
        __syncthreads();
    }
    for (int i = tid; i < total; i += nThreads) {
        int e = ids[i];
        if (unsigned(e) < unsigned(r.expertCount))
            r.sorted[counts[e] + rank[i]] = i;
    }
    if (!tid)
        *r.padded = offset;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}
__device__ __forceinline__ unsigned gatherFp8(unsigned selector) {
    const unsigned pos = __byte_perm(0x3c383000U, 0x4c484440U, selector & 0x7777);
    return pos | ((selector & 8) << 4) | ((selector & 0x80) << 8) | ((selector & 0x800) << 12) |
           ((selector & 0x8000) << 16);
}
__device__ __forceinline__ void mma8(float *v, unsigned a, unsigned b, unsigned x) {
#if __CUDA_ARCH__ >= 1200
    asm("mma.sync.aligned.m16n8k16.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5},{%6},{%7,%7,%7,%7};"
        : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3])
        : "r"(a), "r"(b), "r"(x), "f"(0.f));
#endif
}
__device__ __forceinline__ void mma4(float *v, const unsigned *a, unsigned x, unsigned y, unsigned sa,
                                     unsigned sb) {
#if __CUDA_ARCH__ >= 1200 && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) ||       \
                              defined(__CUDA_ARCH_FAMILY_SPECIFIC__))
    const unsigned short z = 0;
    asm("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},{%10},{%11,%11},{%12},{%11,%11};"
        : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(x), "r"(y), "r"(sa), "h"(z), "r"(sb));
#endif
}
__device__ __forceinline__ unsigned unpackEight(const unsigned *w, int shift) {
    unsigned lo = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned a = w[i] >> shift;
        lo |= ((a & 15) | ((a >> 12) & 0xf0)) << (i * 8);
    }
    return lo;
}
__device__ __forceinline__ unsigned scaleAt(uint2 scales, int panel, bool upper) {
    const int pos = (panel / 2) * 4 + (panel % 2) + 2 * upper;
    return ((pos < 4 ? scales.x : scales.y) >> (8 * (pos % 4))) & 255;
}
__device__ __forceinline__ float normalScale(unsigned encoded) {
    return __half2float(__ushort_as_half(encoded << 7)) * (1.f / 128.f);
}
__device__ __forceinline__ float normalScaleUnscaled(unsigned encoded) {
    return __half2float(__ushort_as_half(encoded << 7));
}
template <bool Eight, int Warps, int Stripes = 1, int DownPrefetch = 4>
__global__ __launch_bounds__(Warps * Stripes * 32, 4)
void project(Projection weights, Packed x, Routes r, half *output, int n, int k, int divisor,
                        bool down) {
#if __CUDA_ARCH__ >= 1200
    const int tile = blockIdx.y;
#if CUDART_VERSION >= 12000
    // For down projection, r.padded and r.experts[] were already finalized by prepare() two
    // kernels ago. Exit empty tiles immediately before waiting on quantize() to free SM slots!
    if (down) {
        if (tile * 8 >= *r.padded) {
            cudaTriggerProgrammaticLaunchCompletion();
            return;
        }
        if constexpr (DownPrefetch != 0) {
            const int expert = r.experts[tile];
            const int lane = threadIdx.x & 31;
            const int warp = (threadIdx.x >> 5) % Warps;
            const int stripeInBlock = threadIdx.x / (32 * Warps);
            const int stripe = blockIdx.x * Stripes + stripeInBlock;
            const auto *wBytes = reinterpret_cast<const uint8_t *>(weights.weights + size_t(expert) * n * k / 8);
            const auto *sBytes = reinterpret_cast<const uint8_t *>(weights.scales + size_t(expert) * n * k / 16);
            const int kGroups = k / 16;
            const int pfLimit = (DownPrefetch < 0) ? kGroups : min(kGroups, warp + DownPrefetch * Warps);
            for (int kg = warp; kg < pfLimit; kg += Warps) {
                const int stripeId = kg * (n / 64) + stripe;
                if ((lane & 7) == 0) {
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(wBytes + size_t(stripeId) * 512 + (lane >> 3) * 128));
                }
                if (lane == 0) {
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(sBytes + size_t(stripeId) * 64));
                }
            }
        }
    }
    cudaGridDependencySynchronize();
#endif
    if (!down && tile * 8 >= *r.padded) {
#if CUDART_VERSION >= 12000
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }
    const int expert = r.experts[tile], lane = threadIdx.x % 32, warp = threadIdx.x / 32 % Warps;
    const int stripeInBlock = threadIdx.x / (32 * Warps), stripe = blockIdx.x * Stripes + stripeInBlock;
    const int slot = r.sorted[tile * 8 + lane / 4], row = slot < r.rows * r.top ? slot / divisor : 0;
    const auto *weight = reinterpret_cast<const uint4 *>(weights.weights + size_t(expert) * n * k / 8);
    const auto *sf = reinterpret_cast<const uint2 *>(weights.scales + size_t(expert) * n * k / 16);
    constexpr int groupStep = Eight ? 1 : 4;
    const int kGroups = k / 16;
    const int nStripes = n / 64;
    float acc[4][4]{};
    if constexpr (Eight) {
        const unsigned *aRow = x.codes + size_t(row) * (k / 4) + (lane & 3);
        const int sfLane = lane >> 2;
        int kg = warp;
        if (kg < kGroups) {
            int stripeId = kg * nStripes + stripe;
            uint4 vCur = __ldg(weight + stripeId * 32 + lane);
            uint2 sCur = __ldg(sf + stripeId * 8 + sfLane);
            unsigned aCur = aRow[kg * 4];
            for (; kg < kGroups; kg += Warps) {
                uint4 vNext;
                uint2 sNext;
                unsigned aNext;
                const int kgNext = kg + Warps;
                if (kgNext < kGroups) {
                    const int nextStripeId = kgNext * nStripes + stripe;
                    vNext = __ldg(weight + nextStripeId * 32 + lane);
                    sNext = __ldg(sf + nextStripeId * 8 + sfLane);
                    aNext = aRow[kgNext * 4];
                }
                const unsigned words[4] = {vCur.x, vCur.y, vCur.z, vCur.w};
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const unsigned word = words[p];
                    float dot[4];
                    mma8(dot, gatherFp8(__byte_perm(word, 0, 0x4420)), gatherFp8(__byte_perm(word, 0, 0x4431)), aCur);
                    const float scLo = normalScaleUnscaled(scaleAt(sCur, p, false));
                    const float scHi = normalScaleUnscaled(scaleAt(sCur, p, true));
                    acc[p][0] = fmaf(dot[0], scLo, acc[p][0]);
                    acc[p][1] = fmaf(dot[1], scLo, acc[p][1]);
                    acc[p][2] = fmaf(dot[2], scHi, acc[p][2]);
                    acc[p][3] = fmaf(dot[3], scHi, acc[p][3]);
                }
                vCur = vNext;
                sCur = sNext;
                aCur = aNext;
            }
        }
    } else for (int kg = warp * groupStep; kg < kGroups; kg += Warps * groupStep) {
        const int stripeId = kg * nStripes + stripe;
        if constexpr (false) {
        } else {
            // K64 has four independent K16 weight scales. Reassemble the MMA
            // registers from the same 16x64 panels used by the FP16 fallback.
            uint4 words[2][4];
            uint2 scales[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                scales[i] = sf[(stripeId + i * (n / 64)) * 8 + lane / 4];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int panel = stripeId + (2 * h + (lane % 4) / 2) * (n / 64);
                    words[h][i] = weight[panel * 32 + (lane / 4) * 4 + i];
                }
            }
            const unsigned *a = x.codes + size_t(row) * (k / 8) + kg * 2;
            const unsigned sb = *reinterpret_cast<const unsigned *>(x.scales + size_t(row) * (k / 16) + kg);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                unsigned w[4], sa = 0;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    unsigned q[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        q[j] = reinterpret_cast<const unsigned *>(&words[h][j])[p];
                    w[h * 2] = unpackEight(q, (lane & 1) * 4);
                    w[h * 2 + 1] = unpackEight(q, (lane & 1) * 4 + 8);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    sa |= unsigned(__nv_fp8_e4m3(normalScale(scaleAt(scales[i], p, lane & 1))).__x) << (8 * i);
                mma4(acc[p], w, a[lane % 4], a[4 + lane % 4], sa, sb);
            }
        }
    }
    __shared__ float partial[Stripes][Warps][32][4][4];
#pragma unroll
    for (int p = 0; p < 4; ++p)
        for (int j = 0; j < 4; ++j)
            partial[stripeInBlock][warp][lane][p][j] = acc[p][j];
    __syncthreads();
#if CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    for (int p = warp; p < 4; p += Warps) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int route = r.sorted[tile * 8 + 2 * (lane % 4) + (j & 1)];
            if (route >= r.rows * r.top)
                continue;
            float sum = partial[stripeInBlock][0][lane][p][j];
#pragma unroll
            for (int z = 1; z < Warps; ++z)
                sum += partial[stripeInBlock][z][lane][p][j];
            float outer = x.row[route / divisor] * (weights.global[expert] * (Eight ? (1.f / 16384.f) : (1.f / 128.f)));
            if (down)
                outer *= r.scores[route];
            output[size_t(route) * n + stripe * 64 + p * 16 + (j / 2) * 8 + lane / 4] =
                __float2half_rn(sum * outer);
        }
    }
#endif
}
template <class T>
__global__ void reduce(const half * __restrict__ x, const T * __restrict__ addend, T * __restrict__ y,
                       int total, int n, int top, const int * __restrict__ ids, int experts) {
    const int i2 = blockIdx.x * blockDim.x + threadIdx.x;
    const int total2 = total >> 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaGridDependencySynchronize();
#endif
    if (i2 < total2) {
        const int n2 = n >> 1;
        const int row = i2 / n2;
        const int col2 = i2 - row * n2;
        const half2 *src2 = reinterpret_cast<const half2 *>(x) + size_t(row) * top * n2 + col2;
        const int *rowIds = ids + row * top;
        float sum0 = 0.f, sum1 = 0.f;
        for (int s = 0; s < top; ++s) {
            if (unsigned(rowIds[s]) < unsigned(experts)) {
                const float2 fv = __half22float2(src2[size_t(s) * n2]);
                sum0 += fv.x;
                sum1 += fv.y;
            }
        }
        if (addend) {
            if constexpr (std::is_same_v<T, float>) {
                const float2 av = reinterpret_cast<const float2 *>(addend)[i2];
                sum0 += av.x;
                sum1 += av.y;
            } else {
                const float2 av = __half22float2(reinterpret_cast<const half2 *>(addend)[i2]);
                sum0 += av.x;
                sum1 += av.y;
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaTriggerProgrammaticLaunchCompletion();
#endif
        if constexpr (std::is_same_v<T, float>) {
            reinterpret_cast<float2 *>(y)[i2] = make_float2(sum0, sum1);
        } else {
            reinterpret_cast<half2 *>(y)[i2] = __float22half2_rn(make_float2(sum0, sum1));
        }
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        cudaTriggerProgrammaticLaunchCompletion();
#endif
    }
}
#endif
} // namespace
#if !defined(CUDA_NO_TENSOR_CORE) && CUDART_VERSION >= 12080
static __device__ const int nativeImage =
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) ||                                 \
    (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH__ >= 1200 && __CUDA_ARCH__ < 1300)
    1;
#else
    0;
#endif
#endif
bool supported() {
#if !defined(CUDA_NO_TENSOR_CORE) && CUDART_VERSION >= 12080
    int device;
    if (cudaGetDevice(&device) != cudaSuccess)
        return false;
    static thread_local int last = -1;
    static thread_local bool available = false;
    if (last != device) {
        if (FastllmCudaGraphIsCapturingFast())
            return false;
        int image = 0;
        cudaDeviceProp prop{};
        available = cudaGetDeviceProperties(&prop, device) == cudaSuccess && prop.major == 12 &&
                    cudaMemcpyFromSymbol(&image, nativeImage, sizeof(image)) == cudaSuccess && image != 0;
        last = device;
    }
    return available;
#else
    return false;
#endif
}
size_t workspaceBytes(int rows, int top, int hidden, int intermediate) {
    const size_t values = std::max(size_t(rows) * hidden, size_t(rows) * top * intermediate);
    return values + (values / 16 + 3) / 4 * 4 + size_t(rows) * top * sizeof(float);
}
void execute(const Operation &op, Arithmetic arithmetic) {
    const auto &[gate, down, r, ids, input, gateOutput, quantized, output, hidden, intermediate, floatInput,
                 limit, addend, beforeReduce] = op;
    const bool floatOutput = floatInput;
    const auto stream = cudaStreamPerThread;
#if !defined(CUDA_NO_TENSOR_CORE) && CUDART_VERSION >= 12080
    const int routes = r.rows * r.top;
    const size_t values = std::max(size_t(r.rows) * hidden, size_t(routes) * intermediate);
    unsigned char *bytes = static_cast<unsigned char *>(quantized);
    Packed q{reinterpret_cast<unsigned *>(bytes), bytes + values,
             reinterpret_cast<float *>(bytes + values + (values / 16 + 3) / 4 * 4)};
    const int tiles = std::min(routes, (routes + 7 * std::min(routes, r.expertCount)) / 8);
    auto launchPdl = [&](dim3 grid, dim3 block, size_t smem, auto kernel, auto &&...args) {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        auto status = cudaLaunchKernelEx(&cfg, kernel, args...);
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
    };
    const size_t prepSmem = std::max(hidden, routes + r.expertCount) * sizeof(int);
    const size_t quantSmem = intermediate * sizeof(float);
    const int prepThreads = (r.expertCount >= 256 && hidden >= 256) ? 256 : 128;
    if (arithmetic == Arithmetic::W4A8) {
        launchPdl(dim3(r.rows + 1), dim3(prepThreads), prepSmem, prepare<true>, input, q, hidden, floatInput, ids, r);
        launchPdl(dim3(2 * intermediate / 64, tiles), dim3(128), 0, project<true, 4, 1, 0>,
                      gate, q, r, gateOutput, 2 * intermediate, hidden, r.top, false);
        launchPdl(dim3(routes), dim3(128), quantSmem, quantize<true, true>,
                  gateOutput, q, intermediate, limit, ids, r.expertCount);
        launchPdl(dim3(hidden / 64, tiles), dim3(128), 0, project<true, 4, 1, 4>,
                  down, q, r, gateOutput, hidden, intermediate, 1, true);
    } else {
        launchPdl(dim3(r.rows + 1), dim3(prepThreads), prepSmem, prepare<false>, input, q, hidden, floatInput, ids, r);
        launchPdl(dim3(2 * intermediate / 64, tiles), dim3(128), 0, project<false, 4, 1, 0>,
                  gate, q, r, gateOutput, 2 * intermediate, hidden, r.top, false);
        launchPdl(dim3(routes), dim3(128), quantSmem, quantize<false, true>,
                  gateOutput, q, intermediate, limit, ids, r.expertCount);
        launchPdl(dim3(hidden / 64, tiles), dim3(128), 0, project<false, 4, 1, 4>,
                  down, q, r, gateOutput, hidden, intermediate, 1, true);
    }
    if (beforeReduce)
        beforeReduce();
    const int count = r.rows * hidden;
    const int count2 = count >> 1;
    if (floatOutput)
        launchPdl(dim3((count2 + 255) / 256), dim3(256), 0, reduce<float>,
                  gateOutput, static_cast<const float *>(addend), static_cast<float *>(output),
                  count, hidden, r.top, ids, r.expertCount);
    else
        launchPdl(dim3((count2 + 255) / 256), dim3(256), 0, reduce<half>,
                  gateOutput, static_cast<const half *>(addend), static_cast<half *>(output),
                  count, hidden, r.top, ids, r.expertCount);
    auto status = cudaPeekAtLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
#else
    throw std::runtime_error("Block-16 FP4 experts require an SM120 family image.");
#endif
}
namespace {
const kernels::Family family{
    16,
    "moe.nvfp4.e4m3.grouped",
    __DATE__ " " __TIME__,
    {{"cuda.moe.block16.marlin", json11::Json::object{{"activation", "fp16"}}},
     {"cuda.moe.block16.sm120.w4a4",
      json11::Json::object{{"activation", "block16 e2m1"}, {"weight", "e2m1 with e4m3 block16 scales"}}},
     {"cuda.moe.block16.sm120.w4a8",
      json11::Json::object{{"activation", "per-row e4m3"}, {"weight", "e2m1 with e4m3 block16 scales"}}}}};
const bool registered = [] {
    kernels::Register(&family);
    return true;
}();
} // namespace
int choose(const Operation &op, const std::function<bool()> &ref) {
    const int selected = kernels::UntunedChoice(family, 2); // W4A8 for supported SM120 batched experts.
    if (selected >= 0) return selected;
    struct Trial {
        const Operation &op;
        const std::function<bool()> &ref;
    } trial{op, ref};
    auto run = [](void *ptr, int mode) {
        auto &t = *static_cast<Trial *>(ptr);
        if (!mode)
            return t.ref();
        execute(t.op, mode == 1 ? Arithmetic::W4A4 : Arithmetic::W4A8);
        return true;
    };
    kernels::CudaOutputsCase c{
        {&trial, run, [](void *, int) { return std::string{}; }, nullptr, 0, false},
        {{op.output, size_t(op.routes.rows) * op.hidden, op.floatInput ? FLOAT32 : FLOAT16}}};
    uint32_t limitBits = 0;
    if (op.limit > 0)
        std::memcpy(&limitBits, &op.limit, sizeof(limitBits));
    kernels::Signature sig{{family.id, FastllmCudaRuntimeArch(), FastllmCudaGetDevice(), op.routes.rows, op.hidden,
                            op.intermediate, op.routes.top, op.routes.expertCount, op.floatInput, limitBits}};
    auto validate = [](void *ptr, int impl, double &l2, std::string &reason) {
        auto &c = *static_cast<kernels::CudaOutputsCase *>(ptr);
        return kernels::ValidateCudaOutputs(c.operation, c.outputs.data(), c.outputs.size(), impl, l2, reason,
                                            impl != 0);
    };
    return kernels::Select({&family, sig, &c, FastllmCudaGraphIsCapturing() || FastllmCudaGraphMemoryPoolActive(),
                            kernels::CudaOutputsUnsupported, kernels::CudaOutputsMeasure, validate,
                            kernels::CudaHardware});
}
} // namespace fastllm::cuda::block16
