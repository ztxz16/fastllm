// SM89/SM120 Qwen4 GDN. Adapted from Basalt v0.7.0 gdn_prompt.cu (MIT) and Infernix
// (Apache-2.0). License texts and attribution are in third_party/basalt_i8.
// Each CTA carries its FP32 state across 16-token chunks. The grouped FP16 Q/K,
// convolution history and [value head, key, value] state follow fastllm's layout.
#include "fastllm.h"
#include "fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-conv.cuh"
#include "devices/cuda/fastllm-cuda-device-scope.h"
#include "utils.h"
#include "devices/cuda/qwen4-resident-gdn.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <atomic>
#include <type_traits>
#include <cmath>
#include <cstdlib>
#include <string>

namespace fastllm {
namespace {
constexpr int S = 128, HK = 16;
// the key/value-head counts this file runs, and the qkv channels they give
template <int HK_T, int HV_T> __host__ __device__ constexpr int conv_channels_kh() { return 2 * HK_T * S + HV_T * S; }
template <int HV> __host__ __device__ constexpr int conv_channels() { return conv_channels_kh<HK, HV>(); }
constexpr int CK = 16;     // tokens per chunk
constexpr int NTH = 256;   // threads of the prepare kernel
constexpr float kLog2E = 1.4426950408889634f;

// q/k of one key head and chunk; shared by the key head's value heads
template <typename T = half>
struct alignas(256) QkChunkT {
    T q[CK * S];
    T k[CK * S];
};
using QkChunk = QkChunkT<half>;
// With G_i = sum_{t<=i} g_t and L_ij = beta_i exp(G_i - G_j) k_i.k_j (j < i):
// solve = (I + L)^-1 diag(beta), mqk_ij = exp(G_i - G_j) q_i.k_j (j <= i).
struct alignas(256) Control {
    float solve[CK * CK];
    float mqk[CK * CK];
    float prefix[CK];   // exp(G_i)
    float suffix[CK];   // exp(G_last - G_i)
    uint32_t pad[32];
};
static_assert(sizeof(QkChunkT<half>) == 8192 && sizeof(QkChunkT<__nv_bfloat16>) == 8192 && sizeof(Control) == 2304, "packet sizes");

__host__ __device__ constexpr int vector_index(int row, int col) { return row * S + (col ^ (row * 8)); }
__host__ __device__ constexpr int square_index(int row, int col) { return row * CK + (col ^ (((row >> 1) & 3) * 4)); }
// a 16 x 16 matrix in TF32 MMA A-fragment order: lane (row % 8, col % 8 / 2) holds, per 8 columns, (row, even col),
// (row + 8, even col), (row, odd col), (row + 8, odd col) as one 16-byte word (ninfer's control_fragment_index)
__host__ __device__ constexpr int fragment_index(int row, int col) {
    return (col / 8 * 32 + (row % 8) * 4 + (col % 8) / 2) * 4 + (col % 2) * 2 + row / 8;
}

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
template <typename T>
__device__ __forceinline__ uint32_t pack_x2(float lo, float hi);

template <>
__device__ __forceinline__ uint32_t pack_x2<half>(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(out) : "r"(__float_as_uint(hi)), "r"(__float_as_uint(lo)));
    return out;
}

template <>
__device__ __forceinline__ uint32_t pack_x2<__nv_bfloat16>(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <typename T>
__device__ __forceinline__ T from_float_rn(float x);
template <> __device__ __forceinline__ half from_float_rn<half>(float x) { return __float2half_rn(x); }
template <> __device__ __forceinline__ __nv_bfloat16 from_float_rn<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }

template <typename T>
__device__ __forceinline__ void store_x2(T* dst, float a, float b);
template <> __device__ __forceinline__ void store_x2<half>(half* dst, float a, float b) {
    *reinterpret_cast<half2*>(dst) = __floats2half2_rn(a, b);
}
template <> __device__ __forceinline__ void store_x2<__nv_bfloat16>(__nv_bfloat16* dst, float a, float b) {
    *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(a, b);
}
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
template <typename T>
__device__ __forceinline__ void mma_x16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                        unsigned b1);
template <>
__device__ __forceinline__ void mma_x16<half>(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                              unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <>
__device__ __forceinline__ void mma_x16<__nv_bfloat16>(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                                       unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_tf32(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(bytes));
}
// FP16 or BF16 activations
__device__ __forceinline__ float ld1(const half* p) { return __half2float(*p); }
__device__ __forceinline__ float ld1(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float ld1(const float* p) { return *p; }

// The 4-tap causal conv + SiLU of one channel at token t from its inputs t-3 .. t (the history before the call's first
// token), rounded as the activations are stored: the conv runs inside the kernels that read its output.
template <class In>
__device__ __forceinline__ float conv_silu(float v0, float v1, float v2, float x, const float (&w)[4]) {
    const float s = __fmaf_rn(x, w[3], __fmaf_rn(v2, w[2], __fmaf_rn(v1, w[1], __fmul_rn(v0, w[0]))));
    if constexpr (std::is_same<In, __nv_bfloat16>::value) {
        return __bfloat162float(__float2bfloat16_rn(__fdividef(s, 1.0f + __expf(-s))));
    } else {
        return __half2float(__float2half_rz(__fdividef(s, 1.0f + __expf(-s))));
    }
}

template <typename In, int G> struct PrepareShared {
    QkChunkT<In> qk;
    Control control[G];
    float gram[2][CK * CK];   // K K^T and Q K^T before the decays
    float prefix[G][CK];
    float beta[G][CK];
    float lower[G][CK * CK];
    float inv[G][CK * CK];   // (I + L)^-1, square layout
    float sumsq[NTH / 32][CK];   // the q (warps 0 .. 3) and k (4 .. 7) rows' squares, per warp
};

// Block (chunk, key head): a thread per q/k channel of the head for the conv and norm.  The q/k conv, norm and Gram
// products once per key head, then the control of each of its value heads (qh * G, qh * G + 1, ...).
template <class In, int HV, int HK_T = HK, class GateT = In>
__global__ void __launch_bounds__(NTH, 2) gdn_prepare_kernel(const float* __restrict__ hist, const In* __restrict__ qkv,
                                                             const float* __restrict__ conv_w,
                                                             const GateT* __restrict__ gate,
                                                             const GateT* __restrict__ beta, float eps, int T,
                                                             QkChunkT<In>* __restrict__ qk_out, Control* __restrict__ ctl_out,
                                                             int segStart = 0) {
    constexpr int C = conv_channels_kh<HK_T, HV>(), G = HV / HK_T;
    __shared__ PrepareShared<In, G> sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qh = blockIdx.x % HK_T, chunk = blockIdx.x / HK_T;
    const int start = chunk * CK, length = min(CK, T - start);
    const int gStart = segStart + start;
    // the conv: thread = channel (q for warps 0 .. 3, k for 4 .. 7), sliding down the chunk's rows
    const int col = tid & (S - 1), ch = (tid < S ? 0 : HK_T * S) + qh * S + col;
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    const float w[4] = {wv.x, wv.y, wv.z, wv.w};
    const auto input = [&](int t) { return t >= 0 ? ld1(qkv + (int64_t) t * C + ch) : (hist ? hist[ch * 4 + t + 4] : 0.0f); };
    float x0 = input(gStart - 3), x1 = input(gStart - 2), x2 = input(gStart - 1), v[CK];
#pragma unroll
    for (int r = 0; r < CK; ++r) {
        const float x = r < length ? ld1(qkv + (int64_t) (gStart + r) * C + ch) : 0.0f;
        v[r] = r < length ? conv_silu<In>(x0, x1, x2, x, w) : 0.0f;
        x0 = x1; x1 = x2; x2 = x;
    }
    // each row's L2 norm over the head's 128 channels: warp sums, then the four warps of q (k)
#pragma unroll
    for (int r = 0; r < CK; ++r) {
        float sq = v[r] * v[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
        if (lane == 0) sm.sumsq[warp][r] = sq;
    }
    __syncthreads();
    {
        const int w0 = tid < S ? 0 : 4;
        In* dst = tid < S ? sm.qk.q : sm.qk.k;
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            const float inv = rsqrtf(sm.sumsq[w0][r] + sm.sumsq[w0 + 1][r] + sm.sumsq[w0 + 2][r] + sm.sumsq[w0 + 3][r] + eps);
            dst[vector_index(r, col)] = from_float_rn<In>(v[r] * inv);
        }
    }
    if (tid < 32)
#pragma unroll
        for (int j = 0; j < G; ++j) sm.control[j].pad[tid] = 0;
    // the decays of value head qh * G + j, lanes 16 j .. 16 j + 15
    if (tid < CK * G) {
        const int j = tid / CK, i = tid % CK, head = qh * G + j;
        const int live = min(32, CK * G - 32 * warp);
        const unsigned mask = live == 32 ? 0xffffffffu : (1u << live) - 1u;
        const int64_t off = (int64_t) (gStart + i) * HV + head;
        float g = i < length ? ld1(gate + off) : 0.0f;
        sm.beta[j][i] = i < length ? ld1(beta + off) : 0.0f;
#pragma unroll
        for (int o = 1; o < CK; o <<= 1) {
            const float prev = __shfl_up_sync(mask, g, o, CK);
            if (i >= o) g += prev;
        }
        sm.prefix[j][i] = g;
        sm.control[j].prefix[i] = ex2(g * kLog2E);
        const float last = __shfl_sync(mask, g, CK - 1, CK);
        sm.control[j].suffix[i] = ex2((last - g) * kLog2E);
    }
    __syncthreads();
    // K K^T (warp 0) and Q K^T (warp 1) from the q/k the recurrence reads
    if (tid < 64) {
        const In* a = tid < 32 ? sm.qk.k : sm.qk.q;
        float acc[2][4] = {};
#pragma unroll
        for (int off = 0; off < S; off += 16) {
            unsigned af[4];
            ldsm_x4(af[0], af[1], af[2], af[3],
                    smem_addr(a + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, off + (lane >> 4) * 8)));
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                unsigned b[2];
                ldsm_x2(b[0], b[1], smem_addr(sm.qk.k + vector_index(n * 8 + (lane & 7), off + ((lane >> 3) & 1) * 8)));
                mma_x16<In>(acc[n], af[0], af[1], af[2], af[3], b[0], b[1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = lane / 4 + (i / 2) * 8, c = n * 8 + (lane & 3) * 2 + (i & 1);
                sm.gram[warp][r * CK + c] = acc[n][i];
            }
    }
    __syncthreads();
    for (int e = tid; e < G * CK * CK; e += NTH) {
        const int j = e / (CK * CK), r = (e / CK) % CK, c = e % CK;
        // no exponential above the diagonal: the gate sums can be large negatives
        const float decay = r >= c ? ex2((sm.prefix[j][r] - sm.prefix[j][c]) * kLog2E) : 0.0f;
        const float kk = r >= c ? sm.gram[0][r * CK + c] * decay : 0.0f;
        sm.lower[j][r * CK + c] = r > c ? sm.beta[j][r] * kk : 0.0f;
        sm.control[j].mqk[fragment_index(r, c)] = r >= c ? sm.gram[1][r * CK + c] * decay : 0.0f;
    }
    __syncthreads();
    // forward substitution for (I + L)^-1, warp j for value head j, one column per lane
    if (warp < G) {
        const int c = lane & 15;
        const float* lower = sm.lower[warp];
        float* solve = sm.inv[warp];
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            float v = r == c ? 1.0f : 0.0f;
#pragma unroll
            for (int j = 0; j < r; ++j) v = fmaf(-lower[r * CK + j], solve[square_index(j, c)], v);
            if (lane < 16) solve[square_index(r, c)] = v;
            __syncwarp();
        }
    }
    __syncthreads();
    for (int e = tid; e < G * CK * CK; e += NTH) {
        const int j = e / (CK * CK), r = (e / CK) % CK, c = e % CK;
        sm.control[j].solve[fragment_index(r, c)] = sm.inv[j][square_index(r, c)] * sm.beta[j][c];
    }
    __syncthreads();
    const int chunks = (T + CK - 1) / CK;
    constexpr int CW = (int) (sizeof(Control) / 16);
    for (int e = tid; e < G * CW; e += NTH) {
        const int j = e / CW;
        reinterpret_cast<uint4*>(ctl_out + (int64_t) (qh * G + j) * chunks + chunk)[e % CW] =
            reinterpret_cast<const uint4*>(&sm.control[j])[e % CW];
    }
    uint4* qd = reinterpret_cast<uint4*>(qk_out + (int64_t) qh * chunks + chunk);
    const uint4* qs4 = reinterpret_cast<const uint4*>(&sm.qk);
#pragma unroll
    for (int i = tid; i < (int) (sizeof(QkChunkT<In>) / 16); i += NTH) qd[i] = qs4[i];
}

// ---------------------------------------------------------------- the recurrence
// Block (value head, DV-column stripe): DV / 8 consumer warps, warp w owning value columns 8 w .. 8 w + 7 of the
// stripe and all 128 key rows of the state in its MMA accumulators, and one producer warp that streams the chunks
// through a ring of stages (the q/k and control packets by cp.async, the values through the conv).  A consumer never
// waits on another: the state goes from accumulator to MMA operand by movmatrix transposes and the 16 x 16 products
// gather their operand rows by shuffles, so a chunk has no block barrier.  The stripe width comes from a cost model
// of the 5090 (pick_stripe).  Pipeline, warp-local state and stripe cost model adapted from ninfer (Neroued and
// contributors), src/ops/linear_attention/gated_delta_net/recurrence/rtx5090/chunk_recurrence.cuh and
// recurrence/rtx5090/plan.cpp, Apache-2.0: see THIRD_PARTY_LICENSES.
constexpr int ST = 4;   // ring stages
template <typename T = half>
struct alignas(16) QkTileT {
    T q[CK * S];
    T k[CK * S];
};
using QkTile = QkTileT<half>;
struct alignas(16) ControlTile {   // Control without its padding
    float solve[CK * CK];
    float mqk[CK * CK];
    float prefix[CK];
    float suffix[CK];
};
static_assert(sizeof(QkTileT<half>) == sizeof(QkChunkT<half>) && sizeof(QkTileT<__nv_bfloat16>) == sizeof(QkChunkT<__nv_bfloat16>) && sizeof(ControlTile) == 2176, "tile sizes");
template <class In, int DV> struct alignas(16) Stage {
    QkTileT<In> qk;
    ControlTile control;
    In value[CK * DV];   // the stripe's conv inputs, [token][column] swizzled by value_index
};
template <class In, int DV, int Stages = ST> struct ChunkShared {
    Stage<In, DV> stage[Stages];
    uint64_t full[Stages], empty[Stages];
};
// a warp's float2 reads of 8 rows x its 8 columns spread over the banks
template <int DV> __device__ __forceinline__ int value_index(int row, int col) {
    if constexpr (DV == 48) return row * DV + (col ^ (((row >> 2) & 1) * 8));
    else if constexpr (DV >= 32) return row * DV + (col ^ ((row & 3) * 8));
    else if constexpr (DV == 16) return row * DV + (col ^ (((row >> 1) & 1) * 8));
    else return row * DV + col;
}

__device__ __forceinline__ void mbar_init(uint64_t* b, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, unsigned parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("{\n"
                 ".reg .pred done;\n"
                 "wait_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
                 "@!done bra wait_%=;\n"
                 "}" ::"r"(smem_addr(b)),
                 "r"(parity)
                 : "memory");
#else
    asm volatile("{\n"
                 ".reg .pred done;\n"
                 "wait_%=:\n"
                 "mbarrier.test_wait.parity.shared::cta.b64 done, [%0], %1;\n"
                 "@!done bra wait_%=;\n"
                 "}" ::"r"(smem_addr(b)),
                 "r"(parity)
                 : "memory");
#endif
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void mbar_arrive_cp_async(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ unsigned movmatrix_t(unsigned pair) {
    unsigned v;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(v) : "r"(pair));
    return v;
}
// The 8 x 8 transpose of an accumulator pair, FP32 kept: the two 16-bit halves move separately.  Lane (g, t) holding
// X[g][2t], X[g][2t+1] gets X[2t][g] (lo) and X[2t+1][g] (hi).
__device__ __forceinline__ void transpose_fp32(float x, float y, float& lo, float& hi) {
    const unsigned a = __float_as_uint(x), b = __float_as_uint(y);
    const unsigned low = movmatrix_t(__byte_perm(a, b, 0x5410)), high = movmatrix_t(__byte_perm(a, b, 0x7632));
    lo = __uint_as_float(__byte_perm(low, high, 0x5410));
    hi = __uint_as_float(__byte_perm(low, high, 0x7632));
}

template <typename T>
__device__ __forceinline__ void load_16_a(const T* p, int k, int lane, unsigned (&a)[4]) {
    ldsm_x4(a[0], a[1], a[2], a[3], smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k + (lane >> 4) * 8)));
}
template <typename T>
__device__ __forceinline__ void load_16_at(const T* p, int key, int lane, unsigned (&a)[4]) {
    ldsm_x4_t(a[0], a[1], a[2], a[3], smem_addr(p + vector_index((lane & 7) + (lane >> 4) * 8, key + ((lane >> 3) & 1) * 8)));
}
// acc += M[16 x 16] x X[16 x 8], X in accumulator layout (lane (g, t): rows g and g + 8, columns 2t and 2t + 1),
// M in TF32 A-fragment order (fragment_index).  The B operand is X transposed with FP32 kept, the inner coordinate in
// the order 2t, 2t + 1 that M's fragments follow.
__device__ __forceinline__ void matrix_x(float (&acc)[4], const float* m, const float (&x)[4], int lane) {
    float lo0, hi0, lo1, hi1;
    transpose_fp32(x[0], x[1], lo0, hi0);
    transpose_fp32(x[2], x[3], lo1, hi1);
    const uint4 a0 = *reinterpret_cast<const uint4*>(m + lane * 4), a1 = *reinterpret_cast<const uint4*>(m + (32 + lane) * 4);
    mma_tf32(acc, a0.x, a0.y, a0.z, a0.w, __float_as_uint(lo0), __float_as_uint(hi0));
    mma_tf32(acc, a1.x, a1.y, a1.z, a1.w, __float_as_uint(lo1), __float_as_uint(hi1));
}

// The producer only copies: the q/k and control packets and the stripe's raw value rows (zero past T).
template <class In, int HV, int DV, int Stages = ST, int HK_T = HK>
__device__ __forceinline__ void produce(ChunkShared<In, DV, Stages>& sm, const In* __restrict__ qkv, const QkChunkT<In>* __restrict__ qk,
                                        const Control* __restrict__ ctl, int head, int vstart, int chunks, int T, int lane,
                                        int segStart = 0) {
    constexpr int C = conv_channels_kh<HK_T, HV>();
    constexpr int PER_ROW = DV * (int) sizeof(In) / 16, EL = 16 / (int) sizeof(In);   // 16-byte pieces a row, values a piece
    const QkChunkT<In>* qsrc = qk + (int64_t) (head / (HV / HK_T)) * chunks;
    const Control* csrc = ctl + (int64_t) head * chunks;
    const In* vsrc = qkv + (int64_t) segStart * C + 2 * HK_T * S + head * S + vstart;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % Stages;
        if (chunk >= Stages) mbar_wait(&sm.empty[slot], ((chunk / Stages) - 1) & 1);
        Stage<In, DV>& st = sm.stage[slot];
        const uint4* qs = reinterpret_cast<const uint4*>(qsrc + chunk);
        uint4* qd = reinterpret_cast<uint4*>(&st.qk);
#pragma unroll
        for (int i = lane; i < (int) (sizeof(QkTileT<In>) / 16); i += 32) cp16(qd + i, qs + i, 16);
        const uint4* cs = reinterpret_cast<const uint4*>(csrc + chunk);
        uint4* cd = reinterpret_cast<uint4*>(&st.control);
#pragma unroll
        for (int i = lane; i < (int) (sizeof(ControlTile) / 16); i += 32) cp16(cd + i, cs + i, 16);
#pragma unroll
        for (int i = lane; i < CK * PER_ROW; i += 32) {
            const int row = i / PER_ROW, col = (i % PER_ROW) * EL, t = chunk * CK + row;
            cp16(st.value + value_index<DV>(row, col), vsrc + (int64_t) (t < T ? t : 0) * C + col, t < T ? 16 : 0);
        }
        mbar_arrive_cp_async(&sm.full[slot]);
    }
}

__device__ __forceinline__ float2 ld2(const half* p) { return __half22float2(*reinterpret_cast<const half2*>(p)); }
__device__ __forceinline__ float2 ld2(const __nv_bfloat16* p) { return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p)); }

// The consumers convolve their own values: lane (g, t) the rows g and g + 8 of its columns 2t, 2t + 1, from the rows
// g - 3 .. g and g + 5 .. g + 8; the rows before the chunk are the previous chunk's 13 .. 15 (lanes g = 5 .. 7 keep
// their row g + 8), or the history before the first.
template <class In, int HV, int DV, int Stages = ST, int HK_T = HK>
__device__ __forceinline__ void consume(ChunkShared<In, DV, Stages>& sm, float* __restrict__ state, const float* __restrict__ hist,
                                        const In* __restrict__ qkv, const float* __restrict__ conv_w, In* __restrict__ y,
                                        int head, int vstart, int chunks, int T, int warp, int lane, int segStart = 0) {
    constexpr int MT = S / 16;   // key tiles
    const int g = lane / 4, t = lane & 3;
    const size_t rs = S;   // state row stride: state[value head][key][value]
    const float scale = rsqrtf((float) S);
    const int col = warp * 8 + t * 2;
    float st[MT][4];   // S[key][value] tiles as MMA accumulators
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int key = m * 16 + g, v = head * S * S + vstart + col;
        const float2 a = *reinterpret_cast<const float2*>(state + key * rs + v);
        const float2 b = *reinterpret_cast<const float2*>(state + (key + 8) * rs + v);
        st[m][0] = a.x; st[m][1] = a.y; st[m][2] = b.x; st[m][3] = b.y;
    }
    const int ch = 2 * HK_T * S + head * S + vstart + col;
    float w0[4], w1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { w0[i] = conv_w[ch * 4 + i]; w1[i] = conv_w[(ch + 1) * 4 + i]; }
    constexpr int C_CH = conv_channels_kh<HK_T, HV>();
    float2 last = make_float2(0.0f, 0.0f);
    if (g >= 5) {
        const int prevT = segStart + g - 8;
        if (prevT >= 0 && qkv != nullptr) {
            last = ld2(qkv + (int64_t) prevT * C_CH + ch);
        } else if (hist) {
            last = make_float2(hist[ch * 4 + prevT + 4], hist[(ch + 1) * 4 + prevT + 4]);
        }
    }
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % Stages;
        float2 prev[3];
#pragma unroll
        for (int i = 0; i < 3; ++i)
            prev[i] = make_float2(__shfl_sync(0xffffffffu, last.x, (5 + i) * 4 + t), __shfl_sync(0xffffffffu, last.y, (5 + i) * 4 + t));
        mbar_wait(&sm.full[slot], (chunk / Stages) & 1);
        const Stage<In, DV>& sg = sm.stage[slot];
        const ControlTile& p = sg.control;
        float hist_acc[4] = {}, pred[4] = {};
        // pred = K S and hist = Q S (FP16 MMA, the state rounded to FP16 as their shared B operand)
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            unsigned ka[4], qa[4];
            load_16_a(sg.qk.k, m * 16, lane, ka);
            load_16_a(sg.qk.q, m * 16, lane, qa);
            const unsigned b0 = movmatrix_t(pack_x2<In>(st[m][0], st[m][1]));
            const unsigned b1 = movmatrix_t(pack_x2<In>(st[m][2], st[m][3]));
            mma_x16<In>(pred, ka[0], ka[1], ka[2], ka[3], b0, b1);
            mma_x16<In>(hist_acc, qa[0], qa[1], qa[2], qa[3], b0, b1);
        }
        // the values: the conv of rows g and g + 8
        float2 x[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = g - 3 + i;
            x[i] = row >= 0 ? ld2(sg.value + value_index<DV>(row, col)) : row == -3 ? prev[0] : row == -2 ? prev[1] : prev[2];
            x[4 + i] = ld2(sg.value + value_index<DV>(g + 5 + i, col));
        }
        last = x[7];
        const bool live0 = chunk * CK + g < T, live1 = chunk * CK + g + 8 < T;
        const float v00 = live0 ? conv_silu<In>(x[0].x, x[1].x, x[2].x, x[3].x, w0) : 0.0f;
        const float v01 = live0 ? conv_silu<In>(x[0].y, x[1].y, x[2].y, x[3].y, w1) : 0.0f;
        const float v10 = live1 ? conv_silu<In>(x[4].x, x[5].x, x[6].x, x[7].x, w0) : 0.0f;
        const float v11 = live1 ? conv_silu<In>(x[4].y, x[5].y, x[6].y, x[7].y, w1) : 0.0f;
        // residual R = V - diag(prefix) K S
        const float r[4] = {v00 - p.prefix[g] * pred[0], v01 - p.prefix[g] * pred[1],
                            v10 - p.prefix[g + 8] * pred[2], v11 - p.prefix[g + 8] * pred[3]};
        // Delta = solve R
        float d[4] = {};
        matrix_x(d, p.solve, r, lane);
        // out = diag(prefix) Q S + mqk Delta
        hist_acc[0] *= p.prefix[g]; hist_acc[1] *= p.prefix[g];
        hist_acc[2] *= p.prefix[g + 8]; hist_acc[3] *= p.prefix[g + 8];
        matrix_x(hist_acc, p.mqk, d, lane);
        {
            const int t0 = chunk * CK + g;
            In* o = y + ((int64_t) t0 * HV + head) * S + vstart + col;
            if (t0 < T) store_x2(o, hist_acc[0] * scale, hist_acc[1] * scale);
            if (t0 + 8 < T)
                store_x2(o + (int64_t) 8 * HV * S, hist_acc[2] * scale, hist_acc[3] * scale);
        }
        // S = decay S + K^T diag(suffix) Delta; the state stays FP32, Delta goes to In for this product only
        const unsigned db0 = movmatrix_t(pack_x2<In>(d[0] * p.suffix[g], d[1] * p.suffix[g]));
        const unsigned db1 = movmatrix_t(pack_x2<In>(d[2] * p.suffix[g + 8], d[3] * p.suffix[g + 8]));
        const float decay = p.prefix[CK - 1];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            st[m][0] *= decay; st[m][1] *= decay; st[m][2] *= decay; st[m][3] *= decay;
            unsigned af[4];
            load_16_at(sg.qk.k, m * 16, lane, af);
            mma_x16<In>(st[m], af[0], af[1], af[2], af[3], db0, db1);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(&sm.empty[slot]);
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int key = m * 16 + g, v = head * S * S + vstart + col;
        *reinterpret_cast<float2*>(state + key * rs + v) = make_float2(st[m][0], st[m][1]);
        *reinterpret_cast<float2*>(state + (key + 8) * rs + v) = make_float2(st[m][2], st[m][3]);
    }
}

template <class In, int HV, int DV, int Stages = ST, int HK_T = HK>
__global__ void __launch_bounds__((DV / 8 + 1) * 32) gdn_chunk_kernel(float* __restrict__ state, const float* __restrict__ hist,
                                                                     const In* __restrict__ qkv,
                                                                     const float* __restrict__ conv_w,
                                                                     const QkChunkT<In>* __restrict__ qk,
                                                                     const Control* __restrict__ ctl,
                                                                     In* __restrict__ y, int T, int segStart = 0) {
    constexpr int NC = DV / 8;   // consumer warps
    extern __shared__ __align__(16) unsigned char backing[];
    auto& sm = *reinterpret_cast<ChunkShared<In, DV, Stages>*>(backing);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.x / (S / DV), vstart = (blockIdx.x % (S / DV)) * DV;
    const int chunks = (T + CK - 1) / CK;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < Stages; ++i) {
            mbar_init(&sm.full[i], 32);   // the producer's cp.async arrivals
            mbar_init(&sm.empty[i], NC);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
    }
    __syncthreads();
    if (warp == NC) produce<In, HV, DV, Stages, HK_T>(sm, qkv, qk, ctl, head, vstart, chunks, T, lane, segStart);
    else consume<In, HV, DV, Stages, HK_T>(sm, state, hist, qkv, conv_w, y, head, vstart, chunks, T, warp, lane, segStart);
}

template <class In, int HV, int MaxDV, int HK_T = HK>
__device__ __forceinline__ void produce_var(ChunkShared<In, MaxDV>& sm, const In* __restrict__ qkv, const QkChunkT<In>* __restrict__ qk,
                                            const Control* __restrict__ ctl, int head, int vstart, int dv, int chunks, int T, int lane) {
    constexpr int C = conv_channels_kh<HK_T, HV>();
    constexpr int EL = 16 / (int) sizeof(In);
    const int perRow = dv * (int) sizeof(In) / 16;
    const int totalPieces = CK * perRow;
    const QkChunkT<In>* qsrc = qk + (int64_t) (head / (HV / HK_T)) * chunks;
    const Control* csrc = ctl + (int64_t) head * chunks;
    const In* vsrc = qkv + 2 * HK_T * S + head * S + vstart;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % ST;
        if (chunk >= ST) mbar_wait(&sm.empty[slot], ((chunk / ST) - 1) & 1);
        Stage<In, MaxDV>& st = sm.stage[slot];
        const uint4* qs = reinterpret_cast<const uint4*>(qsrc + chunk);
        uint4* qd = reinterpret_cast<uint4*>(&st.qk);
#pragma unroll
        for (int i = lane; i < (int) (sizeof(QkTileT<In>) / 16); i += 32) cp16(qd + i, qs + i, 16);
        const uint4* cs = reinterpret_cast<const uint4*>(csrc + chunk);
        uint4* cd = reinterpret_cast<uint4*>(&st.control);
#pragma unroll
        for (int i = lane; i < (int) (sizeof(ControlTile) / 16); i += 32) cp16(cd + i, cs + i, 16);
        for (int i = lane; i < totalPieces; i += 32) {
            const int row = i / perRow, col = (i % perRow) * EL, t = chunk * CK + row;
            cp16(st.value + value_index<MaxDV>(row, col), vsrc + (int64_t) (t < T ? t : 0) * C + col, t < T ? 16 : 0);
        }
        mbar_arrive_cp_async(&sm.full[slot]);
    }
}

template <class In, int HV, int HK_T = HK>
__global__ void __launch_bounds__(7 * 32, 1) gdn_chunk_kernel_3way(float* __restrict__ state, const float* __restrict__ hist,
                                                                   const In* __restrict__ qkv,
                                                                   const float* __restrict__ conv_w,
                                                                   const QkChunkT<In>* __restrict__ qk,
                                                                   const Control* __restrict__ ctl,
                                                                   In* __restrict__ y, int T) {
    constexpr int MaxDV = 48;
    constexpr int MaxNC = 6;
    extern __shared__ __align__(16) unsigned char backing[];
    auto& sm = *reinterpret_cast<ChunkShared<In, MaxDV>*>(backing);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.x / 3, slot3 = blockIdx.x % 3;
    const int vstart = (slot3 == 0) ? 0 : (slot3 == 1 ? 48 : 88);
    const int nc = (slot3 == 0) ? 6 : 5;
    const int dv = nc * 8;
    const int chunks = (T + CK - 1) / CK;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < ST; ++i) {
            mbar_init(&sm.full[i], 32);
            mbar_init(&sm.empty[i], nc);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
    }
    __syncthreads();
    if (warp == MaxNC) produce_var<In, HV, MaxDV, HK_T>(sm, qkv, qk, ctl, head, vstart, dv, chunks, T, lane);
    else if (warp < nc) consume<In, HV, MaxDV, ST, HK_T>(sm, state, hist, qkv, conv_w, y, head, vstart, chunks, T, warp, lane);
}

constexpr int valueHeads = 32;
constexpr int headSize = 128;
constexpr int channels = 8192;
constexpr int hidden = valueHeads * headSize;

template <typename T = half, int HK_T = HK, int HV_T = valueHeads>
__global__ __launch_bounds__(256, 6)
void NormalizeAndGate(const T *__restrict__ core, const T *__restrict__ z,
                      const float *__restrict__ weight, float eps, T *__restrict__ out, bool tiledOutput,
                      int segStart = 0) {
    const int localTok = blockIdx.x;
    const int tok = segStart + localTok;
    const int lane = threadIdx.x & 31;
    const int col4 = lane << 2;
    const float4 w4 = *reinterpret_cast<const float4 *>(weight + col4);
    for (int head = threadIdx.x >> 5; head < HV_T; head += blockDim.x >> 5) {
        const size_t cBase = (size_t(localTok) * HV_T + head) * headSize;
        const size_t zBase = (size_t(tok) * HV_T + head) * headSize;
        const int outputHead = tiledOutput ? (head % (HV_T / HK_T)) * HK_T + head / (HV_T / HK_T) : head;
        const size_t outputBase = (size_t(tok) * HV_T + outputHead) * headSize;
        const uint2 cRaw = __ldcs(reinterpret_cast<const uint2 *>(core + cBase + col4));
        const uint2 zRaw = __ldcs(reinterpret_cast<const uint2 *>(z + zBase + col4));
        const float2 c01 = ld2(reinterpret_cast<const T *>(&cRaw.x));
        const float2 c23 = ld2(reinterpret_cast<const T *>(&cRaw.y));
        const float2 z01 = ld2(reinterpret_cast<const T *>(&zRaw.x));
        const float2 z23 = ld2(reinterpret_cast<const T *>(&zRaw.y));
        float sum = fmaf(c01.x, c01.x, fmaf(c01.y, c01.y, fmaf(c23.x, c23.x, c23.y * c23.y)));
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        const float inv = rsqrtf(sum * (1.0f / float(headSize)) + eps);
        const float o0 = c01.x * inv * w4.x * (1.f / (1.f + __expf(-z01.x)));
        const float o1 = c01.y * inv * w4.y * (1.f / (1.f + __expf(-z01.y)));
        const float o2 = c23.x * inv * w4.z * (1.f / (1.f + __expf(-z23.x)));
        const float o3 = c23.y * inv * w4.w * (1.f / (1.f + __expf(-z23.y)));
        *reinterpret_cast<uint2 *>(out + outputBase + col4) = make_uint2(
            pack_x2<T>(o0, o1), pack_x2<T>(o2, o3));
    }
}

// Fuses NormalizeAndGate with exact FP16-rounded block-128 FP8 quantization for CUTLASS out_proj.
// 1 token per CTA (8 warps across consecutive heads) preserves contiguous DRAM/L2 row locality.
__global__ __launch_bounds__(256, 6)
void NormalizeAndGateQuantFp8(const half *__restrict__ core, const half *__restrict__ z,
                              const float *__restrict__ weight, float eps,
                              uint8_t *__restrict__ quantOut, float *__restrict__ scalesOut,
                              int tokens, bool tiledOutput, int segStart = 0) {
    const int localTok = blockIdx.x;
    const int tok = segStart + localTok;
    const int lane = threadIdx.x & 31;
    const int col4 = lane << 2;
    const float4 w4 = *reinterpret_cast<const float4 *>(weight + col4);
    for (int head = threadIdx.x >> 5; head < valueHeads; head += blockDim.x >> 5) {
        const size_t cBase = (size_t(localTok) * valueHeads + head) * headSize;
        const size_t zBase = (size_t(tok) * valueHeads + head) * headSize;
        const int outputHead = tiledOutput ? (head % (valueHeads / HK)) * HK + head / (valueHeads / HK) : head;
        const size_t outputBase = (size_t(tok) * valueHeads + outputHead) * headSize;
        const uint2 cRaw = __ldcs(reinterpret_cast<const uint2 *>(core + cBase + col4));
        const uint2 zRaw = __ldcs(reinterpret_cast<const uint2 *>(z + zBase + col4));
        const float2 c01 = __half22float2(*reinterpret_cast<const half2 *>(&cRaw.x));
        const float2 c23 = __half22float2(*reinterpret_cast<const half2 *>(&cRaw.y));
        const float2 z01 = __half22float2(*reinterpret_cast<const half2 *>(&zRaw.x));
        const float2 z23 = __half22float2(*reinterpret_cast<const half2 *>(&zRaw.y));
        float sum = fmaf(c01.x, c01.x, fmaf(c01.y, c01.y, fmaf(c23.x, c23.x, c23.y * c23.y)));
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        const float inv = rsqrtf(sum * (1.0f / float(headSize)) + eps);
        const float o0 = c01.x * inv * w4.x * (1.f / (1.f + __expf(-z01.x)));
        const float o1 = c01.y * inv * w4.y * (1.f / (1.f + __expf(-z01.y)));
        const float o2 = c23.x * inv * w4.z * (1.f / (1.f + __expf(-z23.x)));
        const float o3 = c23.y * inv * w4.w * (1.f / (1.f + __expf(-z23.y)));
        // Round through FP16 to preserve the exact quantization boundary of NormalizeAndGate -> FP8 quant.
        const float2 f01 = __half22float2(__floats2half2_rn(o0, o1));
        const float2 f23 = __half22float2(__floats2half2_rn(o2, o3));
        float maxAbs = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            maxAbs = fmaxf(maxAbs, __shfl_down_sync(0xffffffffu, maxAbs, offset));
        maxAbs = __shfl_sync(0xffffffffu, maxAbs, 0);
        const float scale = fmaxf(maxAbs, 1.0e-10f) * (1.0f / 448.0f);
        if (lane == 0) {
            scalesOut[size_t(outputHead) * tokens + tok] = scale;
        }
        const float invScale = 1.0f / scale;
        uint16_t lo, hi;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(f01.y * invScale), "f"(f01.x * invScale));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(f23.y * invScale), "f"(f23.x * invScale));
        reinterpret_cast<uint32_t *>(quantOut + outputBase)[lane] =
            static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
}

template <typename T = half, int C_CH = channels>
__global__ void SaveConvHistory(const T *qkv, float *history, int tokens) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= C_CH) return;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        history[4 * col + i] = ld1(qkv + size_t(tokens - 4 + i) * C_CH + col);
    }
}

bool Dense(const Data &tensor, DataType type, const std::vector<int> &devices, size_t count);

template <typename T, int HK_T, int HV_T>
bool RunResidentGdnPromptTyped(const Data &qkv, const Data &conv, Data &history, const Data &decay,
                            const Data &beta, const Data &z, const Data &norm, Data &state,
                            Data &output, int tokens, float eps, bool tiledOutput) {
    constexpr int kChannels = conv_channels_kh<HK_T, HV_T>();
    constexpr int kHidden = HV_T * headSize;
    constexpr DataType kActType = std::is_same<T, __nv_bfloat16>::value ? BFLOAT16 : FLOAT16;
    const auto &devices = qkv.dataDeviceIds;
    const size_t rows = tokens;
    const bool empty = history.dims.empty();
    const bool fp32Gates = (beta.dataType == FLOAT32 && decay.dataType == FLOAT32);
    const DataType gateType = fp32Gates ? FLOAT32 : kActType;
    if (!Dense(qkv, kActType, devices, rows * kChannels) || !Dense(z, kActType, devices, rows * kHidden) ||
        !Dense(beta, gateType, devices, rows * HV_T) || !Dense(decay, gateType, devices, rows * HV_T) ||
        !Dense(conv, FLOAT32, devices, kChannels * 4) || !Dense(norm, FLOAT32, devices, headSize) ||
        !Dense(state, FLOAT32, devices, HV_T * headSize * headSize) ||
        (!empty && (history.dims != std::vector<int>{1, kChannels, 4} || !Dense(history, FLOAT32, devices, kChannels * 4)))) {
        return false;
    }

    static std::atomic<int> deviceSms[64]{};
    static std::atomic<bool> configured[64]{};
    const int id = devices.front();
    if (id < 0 || id >= 64) return false;
    int sms = deviceSms[id].load(std::memory_order_acquire);
    if (sms <= 0) {
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, id) != cudaSuccess || sms <= 0) sms = 128;
        deviceSms[id].store(sms, std::memory_order_release);
    }
    const int mode = (HV_T <= 16)
        ? (sms >= 64 ? 32 : 64)
        : ((sms >= 96 && sms < 128) ? 48 : (sms >= 128 ? 32 : 64));
    if (!configured[id].load(std::memory_order_acquire)) {
        bool ok =
            cudaFuncSetAttribute(gdn_chunk_kernel<T, HV_T, 32, ST, HK_T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 int(sizeof(ChunkShared<T, 32>))) == cudaSuccess &&
            cudaFuncSetAttribute(gdn_chunk_kernel<T, HV_T, 64, ST, HK_T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 int(sizeof(ChunkShared<T, 64>))) == cudaSuccess &&
            cudaFuncSetAttribute(gdn_chunk_kernel_3way<T, HV_T, HK_T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 int(sizeof(ChunkShared<T, 48>))) == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
            return false;
        }
        configured[id].store(true, std::memory_order_release);
    }
    if (empty) {
        history.dataType = FLOAT32; history.UpdateUnitSize(); history.Resize({1, kChannels, 4});
        history.dataDevice = CUDA; history.dataDeviceIds = devices; history.Allocate(false);
    }
    output.dataType = kActType; output.UpdateUnitSize(); output.Resize({1, tokens, kHidden});
    output.dataDevice = CUDA; output.dataDeviceIds = devices; output.Allocate(false);

    const auto *input = static_cast<const T *>(qkv.cudaData);
    const auto *convWeights = static_cast<const float *>(conv.cudaData);
    auto *convState = static_cast<float *>(history.cudaData);
    const float *previous = empty ? nullptr : convState;
    auto stream = cudaStreamPerThread;

    const size_t chunks = (rows + CK - 1) / CK;
    const size_t packetBytes = chunks * (HK_T * sizeof(QkChunkT<T>) + HV_T * sizeof(Control));
    struct Workspace {
        void *data = nullptr;
        ~Workspace() { if (data) FastllmCudaFree(data); }
    } scratch;
    if (FastllmCudaTryMalloc(&scratch.data, packetBytes + rows * kHidden * sizeof(T)) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS)
        return false;
    auto *qk = static_cast<QkChunkT<T> *>(scratch.data);
    auto *control = reinterpret_cast<Control *>(qk + HK_T * chunks);
    auto *core = reinterpret_cast<T *>(static_cast<char *>(scratch.data) + packetBytes);
    // HF/FLA l2norm uses rsqrt(sum(x^2) + 1e-6f), not sum(x^2) + 1e-6f * headSize.
    if (fp32Gates) {
        gdn_prepare_kernel<T, HV_T, HK_T, float><<<HK_T * chunks, NTH, 0, stream>>>(
            previous, input, convWeights, static_cast<const float *>(decay.cudaData), static_cast<const float *>(beta.cudaData),
            1e-6f, tokens, qk, control);
    } else {
        gdn_prepare_kernel<T, HV_T, HK_T, T><<<HK_T * chunks, NTH, 0, stream>>>(
            previous, input, convWeights, static_cast<const T *>(decay.cudaData), static_cast<const T *>(beta.cudaData),
            1e-6f, tokens, qk, control);
    }
    if (mode == 48) {
        gdn_chunk_kernel_3way<T, HV_T, HK_T><<<HV_T * 3, 7 * 32, sizeof(ChunkShared<T, 48>), stream>>>(
            static_cast<float *>(state.cudaData), previous, input, convWeights, qk, control, core, tokens);
    } else if (mode == 64) {
        gdn_chunk_kernel<T, HV_T, 64, ST, HK_T><<<HV_T * 2, 9 * 32, sizeof(ChunkShared<T, 64>), stream>>>(
            static_cast<float *>(state.cudaData), previous, input, convWeights, qk, control, core, tokens);
    } else {
        gdn_chunk_kernel<T, HV_T, 32, ST, HK_T><<<HV_T * 4, 5 * 32, sizeof(ChunkShared<T, 32>), stream>>>(
            static_cast<float *>(state.cudaData), previous, input, convWeights, qk, control, core, tokens);
    }
    SaveConvHistory<T, kChannels><<<(kChannels + 255) / 256, 256, 0, stream>>>(input, convState, tokens);
    NormalizeAndGate<T, HK_T, HV_T><<<tokens, 8 * 32, 0, stream>>>(
        core, static_cast<const T *>(z.cudaData), static_cast<const float *>(norm.cudaData), eps,
        static_cast<T *>(output.cudaData), tiledOutput);
    AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen4 resident GDN prefill failed.");
    return true;
}

bool Dense(const Data &tensor, DataType type, const std::vector<int> &devices, size_t count) {
    if (tensor.dataType != type || tensor.dataDevice != CUDA || tensor.dataDeviceIds != devices ||
        !tensor.cudaData || tensor.dims.empty() || tensor.strides.size() != tensor.dims.size()) return false;
    size_t stride = 1;
    for (size_t i = tensor.dims.size(); i-- > 0;) {
        if (tensor.strides[i] != stride || tensor.dims[i] <= 0) return false;
        stride *= tensor.dims[i];
    }
    return stride == count;
}

bool ResidentGdnKernelAvailable(int deviceId, int arch) {
    if (deviceId < 0 || deviceId >= 64) return false;
    switch (arch) {
#ifdef FASTLLM_ENABLE_QWEN4_GDN_SM89
        case 89: break;
#endif
#ifdef FASTLLM_ENABLE_QWEN4_GDN_SM120
        case 120: break;
#endif
        default: return false;
    }
    static std::atomic<int> availability[64]{};
    const int cached = availability[deviceId].load(std::memory_order_acquire);
    if (cached != 0) return cached > 0;
    cudaFuncAttributes attr{};
    const bool ok =
        cudaFuncGetAttributes(&attr, gdn_chunk_kernel<half, valueHeads, 32>) == cudaSuccess &&
        attr.binaryVersion == arch && attr.ptxVersion == arch;
    if (!ok) cudaGetLastError();
    availability[deviceId].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}
}  // namespace

bool CanUseResidentGdnPrompt(const Data &qkv, int keyHeads, int vHeads,
                          int keyDim, int valueDim, int tokens) {
    const bool typeOk = (qkv.dataType == FLOAT16 || qkv.dataType == BFLOAT16);
    const bool headsOk = (keyHeads == 16 && vHeads == 32) || (keyHeads == 8 && vHeads == 16);
    if (qkv.dataDevice != CUDA || !typeOk || qkv.dataDeviceIds.size() != 1 ||
        !headsOk || keyDim != S || valueDim != S ||
        tokens < 64) return false;
    CudaDeviceScope device(qkv.dataDeviceIds);
    const int arch = FastllmCudaRuntimeArch();
    return !FastllmCudaGraphIsCapturingFast() &&
           ResidentGdnKernelAvailable(qkv.dataDeviceIds.front(), arch);
}

bool TryResidentGdnPrompt(const Data &qkv, const Data &conv, Data &history, const Data &decay,
                       const Data &beta, const Data &z, const Data &norm, Data &state,
                       Data &output, int tokens, float eps, bool tiledOutput,
                       Data *fusedOutProjWeight, Data *fusedOutProjOut, bool *fusedOutProjDone) {
    if (fusedOutProjDone) *fusedOutProjDone = false;
    const auto &devices = qkv.dataDeviceIds;
    if (devices.size() != 1 || tokens < 64 || !std::isfinite(eps) || eps < 0) return false;
    CudaDeviceScope device(devices);
    const int arch = FastllmCudaRuntimeArch();
    if (FastllmCudaGraphIsCapturingFast() ||
        !ResidentGdnKernelAvailable(devices.front(), arch)) return false;
    const int vHeads = beta.dims.empty() ? 0 : beta.dims.back();
    const int qkvDim = qkv.dims.empty() ? 0 : qkv.dims.back();
    const int kHeads = (qkvDim > vHeads * S && (qkvDim - vHeads * S) % (2 * S) == 0)
        ? (qkvDim - vHeads * S) / (2 * S) : 0;
    if (qkv.dataType == BFLOAT16) {
        if (kHeads == 8 && vHeads == 16) {
            return RunResidentGdnPromptTyped<__nv_bfloat16, 8, 16>(
                qkv, conv, history, decay, beta, z, norm, state, output, tokens, eps, tiledOutput);
        }
        if (kHeads == 16 && vHeads == 32) {
            return RunResidentGdnPromptTyped<__nv_bfloat16, 16, 32>(
                qkv, conv, history, decay, beta, z, norm, state, output, tokens, eps, tiledOutput);
        }
        return false;
    }
    if (qkv.dataType == FLOAT16 && kHeads == 8 && vHeads == 16) {
        return RunResidentGdnPromptTyped<half, 8, 16>(
            qkv, conv, history, decay, beta, z, norm, state, output, tokens, eps, tiledOutput);
    }
    const size_t rows = tokens;
    const bool empty = history.dims.empty();
    if (!Dense(qkv, FLOAT16, devices, rows * channels) || !Dense(z, FLOAT16, devices, rows * hidden) ||
        !Dense(beta, FLOAT16, devices, rows * valueHeads) || !Dense(decay, FLOAT16, devices, rows * valueHeads) ||
        !Dense(conv, FLOAT32, devices, channels * 4) || !Dense(norm, FLOAT32, devices, headSize) ||
        !Dense(state, FLOAT32, devices, valueHeads * headSize * headSize) ||
        (!empty && (history.dims != std::vector<int>{1, channels, 4} || !Dense(history, FLOAT32, devices, channels * 4)))) return false;

    static std::atomic<int> deviceSms[64]{};
    // Cache the optional deep pipeline separately from the ordinary kernels.
    enum { Unconfigured, Standard, Overlap, Sm89DeepRing };
    static std::atomic<int> configured[64]{};
    const int id = devices.front();
    if (id < 0 || id >= 64) return false;
    int sms = deviceSms[id].load(std::memory_order_acquire);
    if (sms <= 0) {
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, id) != cudaSuccess || sms <= 0) sms = 128;
        deviceSms[id].store(sms, std::memory_order_release);
    }
    const int mode = (sms >= 96 && sms < 128) ? 48 : (sms >= 128 ? 32 : 64);
    int config = configured[id].load(std::memory_order_acquire);
    if (config == Unconfigured) {
        bool ok =
            cudaFuncSetAttribute(gdn_chunk_kernel<half, valueHeads, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 int(sizeof(ChunkShared<half, 32>))) == cudaSuccess &&
            cudaFuncSetAttribute(gdn_chunk_kernel<half, valueHeads, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 int(sizeof(ChunkShared<half, 64>))) == cudaSuccess &&
            cudaFuncSetAttribute(gdn_chunk_kernel_3way<half, valueHeads>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 int(sizeof(ChunkShared<half, 48>))) == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
            return false;
        }
        config = Standard;
        if (sms >= 160) {
            if (cudaFuncSetAttribute(gdn_chunk_kernel<half, valueHeads, 32, 8>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     int(sizeof(ChunkShared<half, 32, 8>))) == cudaSuccess)
                config = Overlap;
            else
                cudaGetLastError();
        } else if (arch == 89 && mode == 32) {
            if (cudaFuncSetAttribute(gdn_chunk_kernel<half, valueHeads, 32, 7>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     int(sizeof(ChunkShared<half, 32, 7>))) == cudaSuccess)
                config = Sm89DeepRing;
            else
                cudaGetLastError();
        }
        configured[id].store(config, std::memory_order_release);
    }
    if (empty) {
        history.dataType = FLOAT32; history.UpdateUnitSize(); history.Resize({1, channels, 4});
        history.dataDevice = CUDA; history.dataDeviceIds = devices; history.Allocate(false);
    }
    void *quantPtr = nullptr;
    float *scalesPtr = nullptr;
    bool fuseOutProj = false;
    int outFeatures = 0;
    if (fusedOutProjWeight && fusedOutProjOut && fusedOutProjDone &&
        fusedOutProjWeight->dims.size() == 2 && fusedOutProjWeight->dims[1] == hidden &&
        fusedOutProjWeight->dataDevice == CUDA && fusedOutProjWeight->dataDeviceIds == devices) {
        outFeatures = fusedOutProjWeight->dims[0];
        if (FastllmCudaCutlassCanLinearFP8E4M3Block128(*fusedOutProjWeight, FLOAT16, tokens, hidden, outFeatures) &&
            FastllmCudaCutlassAcquireFp8InputScratch(tokens, hidden, &quantPtr, &scalesPtr)) {
            fusedOutProjOut->dataType = FLOAT16;
            fusedOutProjOut->UpdateUnitSize();
            fusedOutProjOut->Resize({1, tokens, outFeatures});
            fusedOutProjOut->dataDevice = CUDA;
            fusedOutProjOut->dataDeviceIds = devices;
            fusedOutProjOut->Allocate(false);
            fuseOutProj = (fusedOutProjOut->cudaData != nullptr);
        }
    }
    if (!fuseOutProj) {
        output.dataType = FLOAT16; output.UpdateUnitSize(); output.Resize({1, tokens, hidden});
        output.dataDevice = CUDA; output.dataDeviceIds = devices; output.Allocate(false);
    }

    const auto *input = static_cast<const half *>(qkv.cudaData);
    const auto *convWeights = static_cast<const float *>(conv.cudaData);
    auto *convState = static_cast<float *>(history.cudaData);
    const float *previous = empty ? nullptr : convState;
    auto stream = cudaStreamPerThread;

    // On >=160-SM SM120 GPUs (e.g. RTX 5090, 170 SMs), gdn_chunk uses 128 CTAs with 91 KB SMEM (ST=8),
    // leaving 42 idle SMs. Segmenting long prefills (tokens >= 4096) with double-buffered L2-resident
    // scratch overlaps gdn_prepare(s+1) and NormalizeAndGateQuantFp8(s) on the idle SMs behind gdn_chunk(s)
    // with 100% bit-identical state and output semantics.
    const bool useOverlappedSeg = (config == Overlap && fuseOutProj && tokens >= 4096);
    if (useOverlappedSeg) {
        struct OverlapCtx {
            std::atomic<bool> ready{false};
            cudaStream_t chunkStream = nullptr;
            cudaStream_t prepStream = nullptr;
            cudaStream_t normStream = nullptr;
            cudaEvent_t evStart = nullptr;
            cudaEvent_t evPrep[2] = {nullptr, nullptr};
            cudaEvent_t evChunk[2] = {nullptr, nullptr};
            cudaEvent_t evCoreDone[3] = {nullptr, nullptr, nullptr};
            cudaEvent_t evNorm[3] = {nullptr, nullptr, nullptr};
            cudaEvent_t evHist = nullptr;
        };
        static OverlapCtx ctxPool[64];
        OverlapCtx &ctx = ctxPool[id];
        if (!ctx.ready.load(std::memory_order_acquire)) {
            int lowP = 0, highP = 0;
            cudaDeviceGetStreamPriorityRange(&lowP, &highP);
            bool ok = cudaStreamCreateWithPriority(&ctx.chunkStream, cudaStreamNonBlocking, highP) == cudaSuccess &&
                      cudaStreamCreateWithPriority(&ctx.prepStream, cudaStreamNonBlocking, lowP) == cudaSuccess &&
                      cudaStreamCreateWithPriority(&ctx.normStream, cudaStreamNonBlocking, lowP) == cudaSuccess &&
                      cudaEventCreateWithFlags(&ctx.evStart, cudaEventDisableTiming) == cudaSuccess &&
                      cudaEventCreateWithFlags(&ctx.evHist, cudaEventDisableTiming) == cudaSuccess;
            for (int i = 0; i < 2 && ok; ++i) {
                ok = cudaEventCreateWithFlags(&ctx.evPrep[i], cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&ctx.evChunk[i], cudaEventDisableTiming) == cudaSuccess;
            }
            for (int i = 0; i < 3 && ok; ++i) {
                ok = cudaEventCreateWithFlags(&ctx.evCoreDone[i], cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&ctx.evNorm[i], cudaEventDisableTiming) == cudaSuccess;
            }
            if (ok) ctx.ready.store(true, std::memory_order_release);
            else cudaGetLastError();
        }
        if (ctx.ready.load(std::memory_order_acquire)) {
            std::vector<int> segs;
            if (tokens == 8192) {
                // Monotonically decreasing segments: prep(s+1) on 42 idle SMs always finishes before chunk(s),
                // and final 512-token norm epilogue takes only ~6 us.
                segs = {2816, 2560, 2304, 512};
            } else {
                const int tail = std::min(512, (tokens / 4));
                const int rem = tokens - tail;
                const int alignedRem = rem - (rem % CK);
                const int nMain = std::max(1, (alignedRem + 2560 - 1) / 2560);
                int left = alignedRem;
                for (int i = 0; i < nMain; ++i) {
                    int base = ((left / (nMain - i)) + CK - 1) / CK * CK;
                    base = std::min(base, left);
                    if (base > 0) { segs.push_back(base); left -= base; }
                }
                const int finalSeg = tokens - (alignedRem - left);
                if (finalSeg > 0) segs.push_back(finalSeg);
            }
            int maxSeg = 0;
            for (int st : segs) maxSeg = std::max(maxSeg, st);
            const size_t segChunksMax = (size_t(maxSeg) + CK - 1) / CK;
            const size_t segPacketBytes = segChunksMax * (HK * sizeof(QkChunk) + valueHeads * sizeof(Control));
            const size_t pktStride = (segPacketBytes + 255u) & ~size_t(255u);
            const size_t coreStride = (size_t(maxSeg) * hidden * sizeof(half) + 255u) & ~size_t(255u);
            // 2-slot qk/control buffers + 3-slot core buffers so chunk(s) never stalls waiting for norm(s-2).
            struct SegWorkspace {
                void *data = nullptr;
                ~SegWorkspace() { if (data) FastllmCudaFree(data); }
            } segScratch;
            if (FastllmCudaTryMalloc(&segScratch.data, 2 * pktStride + 3 * coreStride) == FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
                auto getPkt = [&](int b, QkChunk *&qk, Control *&ctl) {
                    auto *base = static_cast<char *>(segScratch.data) + size_t(b) * pktStride;
                    qk = reinterpret_cast<QkChunk *>(base);
                    ctl = reinterpret_cast<Control *>(qk + HK * segChunksMax);
                };
                auto getCore = [&](int c) -> half * {
                    auto *base = static_cast<char *>(segScratch.data) + 2 * pktStride + size_t(c) * coreStride;
                    return reinterpret_cast<half *>(base);
                };

                QkChunk *qk0 = nullptr; Control *ctl0 = nullptr;
                getPkt(0, qk0, ctl0);
                gdn_prepare_kernel<half, valueHeads><<<HK * ((segs[0] + CK - 1) / CK), NTH, 0, stream>>>(
                    previous, input, convWeights, static_cast<const half *>(decay.cudaData),
                    static_cast<const half *>(beta.cudaData), 1e-6f, segs[0], qk0, ctl0, 0);
                cudaEventRecord(ctx.evStart, stream);
                cudaStreamWaitEvent(ctx.chunkStream, ctx.evStart, 0);
                cudaStreamWaitEvent(ctx.prepStream, ctx.evStart, 0);
                cudaStreamWaitEvent(ctx.normStream, ctx.evStart, 0);

                const int nSeg = static_cast<int>(segs.size());
                int curStart = 0;
                for (int sIdx = 0; sIdx < nSeg; ++sIdx) {
                    const int b = sIdx & 1;
                    const int cb = sIdx % 3;
                    QkChunk *qk = nullptr; Control *ctl = nullptr;
                    getPkt(b, qk, ctl);
                    half *core = getCore(cb);
                    const int sStart = curStart;
                    const int sT = segs[sIdx];
                    curStart += sT;
                    if (sIdx > 0) cudaStreamWaitEvent(ctx.chunkStream, ctx.evPrep[b], 0);
                    if (sIdx >= 3) cudaStreamWaitEvent(ctx.chunkStream, ctx.evNorm[cb], 0);
                    gdn_chunk_kernel<half, valueHeads, 32, 8><<<valueHeads * 4, 5 * 32, sizeof(ChunkShared<half, 32, 8>), ctx.chunkStream>>>(
                        static_cast<float *>(state.cudaData), previous, input, convWeights, qk, ctl, core, sT, sStart);
                    cudaEventRecord(ctx.evChunk[b], ctx.chunkStream);
                    cudaEventRecord(ctx.evCoreDone[cb], ctx.chunkStream);

                    if (sIdx + 1 < nSeg) {
                        const int nb = (sIdx + 1) & 1;
                        if (sIdx >= 1) cudaStreamWaitEvent(ctx.prepStream, ctx.evChunk[nb], 0);
                        QkChunk *nqk = nullptr; Control *nctl = nullptr;
                        getPkt(nb, nqk, nctl);
                        const int nsT = segs[sIdx + 1];
                        gdn_prepare_kernel<half, valueHeads><<<HK * ((nsT + CK - 1) / CK), NTH, 0, ctx.prepStream>>>(
                            previous, input, convWeights, static_cast<const half *>(decay.cudaData),
                            static_cast<const half *>(beta.cudaData), 1e-6f, nsT, nqk, nctl, curStart);
                        cudaEventRecord(ctx.evPrep[nb], ctx.prepStream);
                    }
                    cudaStreamWaitEvent(ctx.normStream, ctx.evCoreDone[cb], 0);
                    if (sIdx == 0) {
                        SaveConvHistory<<<(channels + 255) / 256, 256, 0, ctx.normStream>>>(input, convState, tokens);
                        cudaEventRecord(ctx.evHist, ctx.normStream);
                    }
                    NormalizeAndGateQuantFp8<<<sT, 8 * 32, 0, ctx.normStream>>>(
                        core, static_cast<const half *>(z.cudaData), static_cast<const float *>(norm.cudaData), eps,
                        static_cast<uint8_t *>(quantPtr), scalesPtr, tokens, tiledOutput, sStart);
                    cudaEventRecord(ctx.evNorm[cb], ctx.normStream);
                }
                cudaStreamWaitEvent(stream, ctx.evNorm[(nSeg - 1) % 3], 0);
                if (nSeg >= 2) cudaStreamWaitEvent(stream, ctx.evNorm[(nSeg - 2) % 3], 0);
                if (nSeg >= 3) cudaStreamWaitEvent(stream, ctx.evNorm[(nSeg - 3) % 3], 0);
                cudaStreamWaitEvent(stream, ctx.evHist, 0);
                AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen4 resident GDN prefill overlapped quant failed.");
                if (FastllmCudaCutlassLinearFP8E4M3Block128FromPreQuant(
                        quantPtr, scalesPtr, *fusedOutProjWeight, *fusedOutProjOut, tokens, hidden, outFeatures)) {
                    *fusedOutProjDone = true;
                    return true;
                }
                // Rare fallback if CUTLASS weight cache declined: materialize gated FP16 via standard path below.
                output.dataType = FLOAT16; output.UpdateUnitSize(); output.Resize({1, tokens, hidden});
                output.dataDevice = CUDA; output.dataDeviceIds = devices; output.Allocate(false);
                fuseOutProj = false;
            }
        }
    }

    if (arch == 89 && mode == 32 && !fuseOutProj) {
        constexpr int kSm89SegTokens = 2048; // multiple of CK=16; 41 MiB working set fits in 72 MiB SM89 L2
        const int segCap = std::min(tokens, kSm89SegTokens);
        const size_t segChunksCap = (size_t(segCap) + CK - 1) / CK;
        const size_t segPacketBytes = segChunksCap * (HK * sizeof(QkChunk) + valueHeads * sizeof(Control));
        struct SegL2Workspace {
            void *data = nullptr;
            ~SegL2Workspace() { if (data) FastllmCudaFree(data); }
        } segScratch;
        if (FastllmCudaTryMalloc(&segScratch.data, segPacketBytes + size_t(segCap) * hidden * sizeof(half)) ==
            FASTLLM_CUDA_TRY_MALLOC_SUCCESS) {
            auto *qk = static_cast<QkChunk *>(segScratch.data);
            auto *control = reinterpret_cast<Control *>(qk + HK * segChunksCap);
            auto *core = reinterpret_cast<half *>(static_cast<char *>(segScratch.data) + segPacketBytes);
            const bool deepRing = (config == Sm89DeepRing);
            for (int sStart = 0; sStart < tokens; sStart += kSm89SegTokens) {
                const int sT = std::min(kSm89SegTokens, tokens - sStart);
                const size_t sChunks = (size_t(sT) + CK - 1) / CK;
                gdn_prepare_kernel<half, valueHeads><<<HK * sChunks, NTH, 0, stream>>>(
                    previous, input, convWeights, static_cast<const half *>(decay.cudaData),
                    static_cast<const half *>(beta.cudaData), 1e-6f, sT, qk, control, sStart);
                if (deepRing) {
                    gdn_chunk_kernel<half, valueHeads, 32, 7><<<valueHeads * 4, 5 * 32, sizeof(ChunkShared<half, 32, 7>), stream>>>(
                        static_cast<float *>(state.cudaData), previous, input, convWeights, qk, control, core, sT, sStart);
                } else {
                    gdn_chunk_kernel<half, valueHeads, 32, ST><<<valueHeads * 4, 5 * 32, sizeof(ChunkShared<half, 32, ST>), stream>>>(
                        static_cast<float *>(state.cudaData), previous, input, convWeights, qk, control, core, sT, sStart);
                }
                NormalizeAndGate<half, HK, valueHeads><<<sT, 8 * 32, 0, stream>>>(
                    core, static_cast<const half *>(z.cudaData), static_cast<const float *>(norm.cudaData),
                    eps, static_cast<half *>(output.cudaData), tiledOutput, sStart);
            }
            SaveConvHistory<<<(channels + 255) / 256, 256, 0, stream>>>(input, convState, tokens);
            AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen4 resident GDN SM89 segmented prefill failed.");
            return true;
        }
    }

    const size_t chunks = (rows + CK - 1) / CK;
    const size_t packetBytes = chunks * (HK * sizeof(QkChunk) + valueHeads * sizeof(Control));
    struct Workspace {
        void *data = nullptr;
        ~Workspace() { if (data) FastllmCudaFree(data); }
    } scratch;
    if (FastllmCudaTryMalloc(&scratch.data, packetBytes + rows * hidden * sizeof(half)) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS)
        return false;
    auto *qk = static_cast<QkChunk *>(scratch.data);
    auto *control = reinterpret_cast<Control *>(qk + HK * chunks);
    auto *core = reinterpret_cast<half *>(static_cast<char *>(scratch.data) + packetBytes);
    gdn_prepare_kernel<half, valueHeads><<<HK * chunks, NTH, 0, stream>>>(
        previous, input, convWeights, static_cast<const half *>(decay.cudaData), static_cast<const half *>(beta.cudaData),
        1e-6f, tokens, qk, control);
    if (mode == 48) {
        gdn_chunk_kernel_3way<half, valueHeads><<<valueHeads * 3, 7 * 32, sizeof(ChunkShared<half, 48>), stream>>>(
            static_cast<float *>(state.cudaData), previous, input, convWeights, qk, control, core, tokens);
    } else if (mode == 64) {
        gdn_chunk_kernel<half, valueHeads, 64><<<valueHeads * 2, 9 * 32, sizeof(ChunkShared<half, 64>), stream>>>(
            static_cast<float *>(state.cudaData), previous, input, convWeights, qk, control, core, tokens);
    } else {
        gdn_chunk_kernel<half, valueHeads, 32><<<valueHeads * 4, 5 * 32, sizeof(ChunkShared<half, 32>), stream>>>(
            static_cast<float *>(state.cudaData), previous, input, convWeights, qk, control, core, tokens);
    }
    SaveConvHistory<<<(channels + 255) / 256, 256, 0, stream>>>(input, convState, tokens);
    if (fuseOutProj) {
        NormalizeAndGateQuantFp8<<<tokens, 8 * 32, 0, stream>>>(
            core, static_cast<const half *>(z.cudaData), static_cast<const float *>(norm.cudaData), eps,
            static_cast<uint8_t *>(quantPtr), scalesPtr, tokens, tiledOutput);
        AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen4 resident GDN prefill quant failed.");
        if (FastllmCudaCutlassLinearFP8E4M3Block128FromPreQuant(
                quantPtr, scalesPtr, *fusedOutProjWeight, *fusedOutProjOut, tokens, hidden, outFeatures)) {
            *fusedOutProjDone = true;
            return true;
        }
        // Rare fallback if CUTLASS weight cache declined: materialize gated FP16 for caller Linear.
        output.dataType = FLOAT16; output.UpdateUnitSize(); output.Resize({1, tokens, hidden});
        output.dataDevice = CUDA; output.dataDeviceIds = devices; output.Allocate(false);
    }
    NormalizeAndGate<<<tokens, 8 * 32, 0, stream>>>(core, static_cast<const half *>(z.cudaData),
        static_cast<const float *>(norm.cudaData), eps, static_cast<half *>(output.cudaData), tiledOutput);
    AssertInFastLLM(cudaGetLastError() == cudaSuccess, "Qwen4 resident GDN prefill failed.");
    return true;
}
}  // namespace fastllm
