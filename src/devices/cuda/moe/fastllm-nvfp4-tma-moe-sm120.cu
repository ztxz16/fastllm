#include "devices/cuda/fastllm-nvfp4-tma-moe-sm120.h"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <map>
#include <mutex>

namespace fastllm::cuda::nvfp4_tma_moe {
namespace {

constexpr int kHistBlocks = 64;
constexpr int kMaxExperts = 256;
constexpr int kMaxSliceBatch = 8192;
constexpr float kProductDivisor = 8.0f;
constexpr float kInvProductDivisor = 0.125f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ __forceinline__ uint32_t smem_u32(const void *p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbarrier_init(uint64_t *bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(bar)), "r"(count));
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t *bar, uint32_t tx_bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(smem_u32(bar)), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t *bar) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n"
                 :: "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbarrier_wait(uint64_t *bar, uint32_t phase) {
    uint32_t addr = smem_u32(bar);
    asm volatile(
        "{\n"
        ".reg .pred P;\n"
        "WAIT_LOOP:\n"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P, [%0], %1;\n"
        "@!P bra WAIT_LOOP;\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory");
}

__device__ __forceinline__ void tma_load_2d(void *dst, const CUtensorMap *map, int x, int y, uint64_t *bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(x), "r"(y), "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(ptr)));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t &r0, uint32_t &r1, const void *ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(smem_u32(ptr)));
}

__device__ __forceinline__ void mma_nvfp4_e4m3(
        float &c0, float &c1, float &c2, float &c3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    constexpr uint16_t bid = 0, tid = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(bid), "h"(tid), "r"(sfb), "h"(bid), "h"(tid));
}

__device__ __forceinline__ void red_add_v4_f32(float *dst, float x, float y, float z, float w) {
    asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}

__device__ __forceinline__ void st_cs_v4_f32(float4 *dst, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__device__ __forceinline__ float decode_e4m3(uint8_t s) {
    __nv_fp8_e4m3 v;
    v.__x = s;
    return static_cast<float>(v);
}

__device__ __forceinline__ uint8_t encode_e4m3_scale(float largest, float divisor) {
    return __nv_cvt_float_to_fp8(__fdiv_rn(largest * divisor, 6.0f), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ uint8_t quant_pair_e2m1(float2 val, float inv_scale) {
    return __nv_cvt_float2_to_fp4x2(make_float2(val.x * inv_scale, val.y * inv_scale),
                                    __NV_E2M1, cudaRoundNearest);
}
#endif

__global__ void SwizzleSingleExpertScalesKernel(
        const uint32_t *__restrict__ src, uint32_t *__restrict__ dst,
        int rows, int k64) {
    const size_t total = size_t(rows) * k64;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int kg = int(idx % k64);
    const int r = int(idx / k64);
    const int blk = r >> 7;
    const int r_in = r & 127;
    const int subrow = r_in & 31;
    const int subcol = r_in >> 5;
    const size_t dstIdx = ((size_t(blk) * k64 + kg) * 32 + subrow) * 4 + subcol;
    dst[dstIdx] = src[idx];
}

struct RouteGroups {
    int *counts;      // [E]
    int *offsets;     // [E + 1]
    int *cursors;     // [E]
    int *assignments; // [routes] packed -> original route id
    int *packedOf;    // [routes] original route id -> packed pos
    int *jobExperts;  // [maxJobs]
    int *jobCols;     // [maxJobs]
    int *numJobs;     // [1]
};

__global__ void CountRoutesHistKernel(const int *__restrict__ indices, int *__restrict__ hist,
                                      int routes, int experts) {
    __shared__ int sh[kMaxExperts];
    const int tid = threadIdx.x;
    sh[tid] = 0;
    __syncthreads();
    const int chunk = (routes + kHistBlocks - 1) / kHistBlocks;
    const int beg = blockIdx.x * chunk;
    const int end = min(routes, beg + chunk);
    for (int r = beg + tid; r < end; r += kMaxExperts) {
        int e = indices[r];
        if ((unsigned)e < (unsigned)experts) atomicAdd(&sh[e], 1);
    }
    __syncthreads();
    hist[blockIdx.x * experts + tid] = sh[tid];
}

__global__ void ScanRoutesJobsKernel(const int *__restrict__ hist, RouteGroups g,
                                     int experts, int columns) {
    __shared__ int sCount[kMaxExperts], sOff[kMaxExperts], sJobs[kMaxExperts], sJobOff[kMaxExperts];
    const int e = threadIdx.x;
    int c = 0;
    if (e < experts) {
        for (int b = 0; b < kHistBlocks; ++b) c += hist[b * experts + e];
    }
    sCount[e] = c;
    int j = (c + columns - 1) / columns;
    sJobs[e] = j;
    __syncthreads();
    if (e == 0) {
        int acc = 0, jacc = 0;
        for (int i = 0; i < experts; ++i) {
            sOff[i] = acc; acc += sCount[i];
            sJobOff[i] = jacc; jacc += sJobs[i];
        }
        g.offsets[experts] = acc;
        *g.numJobs = jacc;
    }
    __syncthreads();
    if (e < experts) {
        g.counts[e] = c;
        g.offsets[e] = sOff[e];
        g.cursors[e] = sOff[e];
        int jb = sJobOff[e];
        for (int k = 0; k < j; ++k) {
            g.jobExperts[jb + k] = e;
            g.jobCols[jb + k] = k * columns;
        }
    }
}

__global__ void PackRoutesKernel(const int *__restrict__ indices, RouteGroups g, int routes) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= routes) return;
    const int e = indices[r];
    const int pos = atomicAdd(&g.cursors[e], 1);
    g.assignments[pos] = r;
    g.packedOf[r] = pos;
}

template <int H, int TopK, bool FloatInput, bool StreamOutF32>
__global__ void PrepareA4InputAndSharedKernel(
        const void *__restrict__ x,
        const void *__restrict__ shared,
        const half *__restrict__ sharedGate,
        const int *__restrict__ packedOf,
        uint8_t *__restrict__ outCodes,
        uint8_t *__restrict__ outScales,
        float *__restrict__ outRowScale,
        float *__restrict__ outF32,
        int tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr int Groups = H / 16; // 128
    const int tok = blockIdx.x;
    if (tok >= tokens) return;
    const int tid = threadIdx.x; // 0..127

    // 1. Initialize FP32 output (gated FP16 shared, ungated FP32 shared, or zero)
    float4 *oPtr = reinterpret_cast<float4 *>(outF32 + size_t(tok) * H + tid * 16);
    auto writeOut = [&](int idx, float4 val) {
        if constexpr (StreamOutF32) st_cs_v4_f32(oPtr + idx, val);
        else oPtr[idx] = val;
    };
    if (shared && sharedGate) {
        const float p = 1.0f / (1.0f + expf(-__half2float(sharedGate[tok])));
        const uint4 *sPtr = reinterpret_cast<const uint4 *>(static_cast<const half *>(shared) + size_t(tok) * H + tid * 16);
        const uint4 u0 = sPtr[0], u1 = sPtr[1];
        const half2 *h0 = reinterpret_cast<const half2 *>(&u0);
        const half2 *h1 = reinterpret_cast<const half2 *>(&u1);
        const float2 f0 = __half22float2(h0[0]), f1 = __half22float2(h0[1]);
        const float2 f2 = __half22float2(h0[2]), f3 = __half22float2(h0[3]);
        writeOut(0, make_float4(__fmul_rn(f0.x, p), __fmul_rn(f0.y, p), __fmul_rn(f1.x, p), __fmul_rn(f1.y, p)));
        writeOut(1, make_float4(__fmul_rn(f2.x, p), __fmul_rn(f2.y, p), __fmul_rn(f3.x, p), __fmul_rn(f3.y, p)));
        const float2 f4 = __half22float2(h1[0]), f5 = __half22float2(h1[1]);
        const float2 f6 = __half22float2(h1[2]), f7 = __half22float2(h1[3]);
        writeOut(2, make_float4(__fmul_rn(f4.x, p), __fmul_rn(f4.y, p), __fmul_rn(f5.x, p), __fmul_rn(f5.y, p)));
        writeOut(3, make_float4(__fmul_rn(f6.x, p), __fmul_rn(f6.y, p), __fmul_rn(f7.x, p), __fmul_rn(f7.y, p)));
    } else if (shared) {
        const float4 *sPtr = reinterpret_cast<const float4 *>(static_cast<const float *>(shared) + size_t(tok) * H + tid * 16);
        writeOut(0, sPtr[0]); writeOut(1, sPtr[1]); writeOut(2, sPtr[2]); writeOut(3, sPtr[3]);
    } else {
        writeOut(0, {}); writeOut(1, {}); writeOut(2, {}); writeOut(3, {});
    }

    // 2. Load 16 activations for this block-16 group
    float2 v[8];
    float localPeak = 0.0f;
    if constexpr (FloatInput) {
        const float4 *xPtr = reinterpret_cast<const float4 *>(static_cast<const float *>(x) + size_t(tok) * H + tid * 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 f = xPtr[i];
            v[i * 2 + 0] = make_float2(f.x, f.y);
            v[i * 2 + 1] = make_float2(f.z, f.w);
            localPeak = fmaxf(localPeak, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
        }
    } else {
        const uint4 *xPtr = reinterpret_cast<const uint4 *>(static_cast<const half *>(x) + size_t(tok) * H + tid * 16);
        const uint4 xu0 = xPtr[0], xu1 = xPtr[1];
        const half2 *xh0 = reinterpret_cast<const half2 *>(&xu0);
        const half2 *xh1 = reinterpret_cast<const half2 *>(&xu1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = __half22float2(xh0[i]);
            v[4 + i] = __half22float2(xh1[i]);
            localPeak = fmaxf(localPeak, fmaxf(fabsf(v[i].x), fabsf(v[i].y)));
            localPeak = fmaxf(localPeak, fmaxf(fabsf(v[4 + i].x), fabsf(v[4 + i].y)));
        }
    }

    float wPeak = localPeak;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) wPeak = fmaxf(wPeak, __shfl_xor_sync(0xffffffff, wPeak, o));
    __shared__ float sPeaks[4];
    if ((tid & 31) == 0) sPeaks[tid >> 5] = wPeak;
    __syncthreads();
    const float rowPeak = fmaxf(fmaxf(sPeaks[0], sPeaks[1]), fmaxf(sPeaks[2], sPeaks[3]));
    const float rowScale = fmaxf(rowPeak * (1.0f / 1536.0f), 1e-6f);
    const float divisor = 1.0f / rowScale;

    const uint8_t sc = encode_e4m3_scale(localPeak, divisor);
    uint32_t cLo = 0, cHi = 0;
    if (sc != 0) {
        const float inv = __fdiv_rn(divisor, decode_e4m3(sc));
        float2 qv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) qv[i] = make_float2(v[i].x * inv, v[i].y * inv);
        asm volatile(
            "{\n"
            ".reg .b8 b0,b1,b2,b3,b4,b5,b6,b7;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b0, %3, %2;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b1, %5, %4;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b2, %7, %6;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b3, %9, %8;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b4, %11, %10;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b5, %13, %12;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b6, %15, %14;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b7, %17, %16;\n"
            "mov.b32 %0, {b0,b1,b2,b3};\n"
            "mov.b32 %1, {b4,b5,b6,b7};\n"
            "}\n"
            : "=r"(cLo), "=r"(cHi)
            : "f"(qv[0].x), "f"(qv[0].y), "f"(qv[1].x), "f"(qv[1].y),
              "f"(qv[2].x), "f"(qv[2].y), "f"(qv[3].x), "f"(qv[3].y),
              "f"(qv[4].x), "f"(qv[4].y), "f"(qv[5].x), "f"(qv[5].y),
              "f"(qv[6].x), "f"(qv[6].y), "f"(qv[7].x), "f"(qv[7].y));
    }
    const uint2 codes = make_uint2(cLo, cHi);
#pragma unroll
    for (int slot = 0; slot < TopK; ++slot) {
        const int packed = packedOf[tok * TopK + slot];
        const size_t idx = size_t(packed) * Groups + tid;
        reinterpret_cast<uint2 *>(outCodes)[idx] = codes;
        outScales[idx] = sc;
        if (tid == 0) outRowScale[packed] = rowScale;
    }
#endif
}

struct alignas(128) TmaMaps {
    CUtensorMap aCodes, bCodes, aScales, bScales;
};

template <int H, int I, int TopK, bool Gate, int Cols, int Feats, int StepK, int Stages,
          int RowWarps, int TokWarps, int BlocksPerSm>
struct TmaCfg {
    [[maybe_unused]] static constexpr int hidden = H, inter = I, topk = TopK;
    static constexpr bool gate = Gate;
    static constexpr int cols = Cols, feats = Feats, step_k = StepK, stages = Stages;
    static constexpr int row_warps = RowWarps, blocks_per_sm = BlocksPerSm;
    static constexpr int k = Gate ? H : I;
    static constexpr int rows = Gate ? I : H;
    static constexpr int branches = Gate ? 2 : 1;
    static constexpr int code_bytes = StepK / 2;
    static constexpr int steps = k / StepK;
    static constexpr int scale_step = StepK / 64;
    static constexpr int scale_box_rows = scale_step * 32;
    static constexpr int scale_box_bytes = 16 * scale_box_rows;
    static constexpr int scale_pack_steps = 256 / StepK;
    static constexpr int warps = RowWarps * TokWarps;
    static constexpr int threads = (warps + 1) * 32;
    static constexpr int warp_cols = Cols / TokWarps;
    static constexpr int warp_feats = Feats / RowWarps;
    static constexpr int mmas_m = warp_cols / 16;
    static constexpr int mmas_n = warp_feats / 8;
    static constexpr int a_scale_stride = k / 16;
    static constexpr int epi_cols = BlocksPerSm > 1 ? 8 : 16;
    static constexpr int epi_stride = warp_feats + 4;
};

template <class C>
__device__ __forceinline__ int swizzle_off(int row, int col_byte) {
    if constexpr (C::step_k == 128)
        return row * 64 + (((col_byte >> 4) ^ ((row >> 1) & 3)) << 4);
    else
        return row * 128 + (((col_byte >> 4) ^ (row & 7)) << 4);
}

template <class C>
struct TmaSmem {
    alignas(128) uint8_t a[C::stages][C::cols * C::code_bytes];
    alignas(128) uint8_t b[C::stages][C::branches][C::feats * C::code_bytes];
    alignas(128) uint32_t aScales[C::stages][C::cols][4];
    alignas(128) uint32_t bScales[C::stages][C::branches][C::scale_box_bytes / 4];
    uint64_t full[C::stages], empty[C::stages];
    int tokens[C::gate ? 1 : C::cols];
    float weights[C::gate ? 1 : C::cols];
};

template <class C>
__global__ __launch_bounds__(C::threads, C::blocks_per_sm)
void TmaNvfp4MoeKernel(
        const __grid_constant__ TmaMaps maps,
        RouteGroups g,
        const float *__restrict__ gateGlobal,
        const float *__restrict__ upGlobal,
        const float *__restrict__ packedRowScale,
        const float *__restrict__ topkScores,
        uint8_t *__restrict__ prodCodes,
        uint8_t *__restrict__ prodScales,
        float *__restrict__ outF32,
        float swigluLimit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    extern __shared__ uint8_t smemRaw[];
    auto &tile = *reinterpret_cast<TmaSmem<C> *>(smemRaw);
    constexpr size_t epiOff = (sizeof(TmaSmem<C>) + 15u) & ~size_t(15u);
    float *epiScratch = reinterpret_cast<float *>(smemRaw + epiOff);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int numJobs = *g.numJobs;
    constexpr int rowTiles = C::rows / C::feats;
    const int totalTasks = numJobs * rowTiles;

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < C::stages; ++s) {
            mbarrier_init(&tile.full[s], 1);
            mbarrier_init(&tile.empty[s], C::warps);
        }
    }
    __syncthreads();

    int epoch = 0;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) * 8);
    const int a_byte = (lane >> 4) * 16;
    const int b_row = lane & 7;
    const int b_byte = ((lane >> 3) & 1) * 16;
    const int a_scale_row = ((lane & 1) * 8) + (lane >> 2);
    const int b_scale_row = lane >> 2;

    constexpr int kChunk = 2;
    for (int item = 0; ; ++item) {
        const int task = (blockIdx.x + (item / kChunk) * gridDim.x) * kChunk + (item % kChunk);
        if (task >= totalTasks) break;
        const int j = task / rowTiles;
        const int rt = task % rowTiles;
        const int e = g.jobExperts[j];
        const int rel = g.jobCols[j];
        const int count = g.counts[e];
        const int cols = min(C::cols, count - rel);
        const int packed = g.offsets[e] + rel;
        const int rowBegin = rt * C::feats;

        if (warp == 0) {
            if (lane == 0) {
                const int bCodeBase = e * (C::rows * C::branches);
                const int bScaleBase = e * ((C::rows * C::branches) / 128) * (C::k / 64) * 32;
                constexpr uint32_t baseBytes = (C::cols + C::branches * C::feats) * C::code_bytes +
                                               C::branches * C::scale_box_bytes;
#pragma unroll 1
                for (int kt = 0; kt < C::steps; ++kt) {
                    const int step = epoch * C::steps + kt;
                    const int stage = step % C::stages;
                    const int sSlot = (step / C::scale_pack_steps) % C::stages;
                    if (step >= C::stages) {
                        const int phase = ((step - C::stages) / C::stages) & 1;
                        mbarrier_wait(&tile.empty[stage], phase);
                    }
                    const bool readScales = (kt % C::scale_pack_steps) == 0;
                    mbarrier_arrive_expect_tx(&tile.full[stage], baseBytes + (readScales ? C::cols * 16u : 0u));
                    tma_load_2d(tile.a[stage], &maps.aCodes, kt * C::code_bytes, packed, &tile.full[stage]);
#pragma unroll
                    for (int br = 0; br < C::branches; ++br) {
                        const int r = rowBegin + br * C::rows;
                        tma_load_2d(tile.b[stage][br], &maps.bCodes, kt * C::code_bytes, bCodeBase + r, &tile.full[stage]);
                        const int sRow = ((r >> 7) * (C::k >> 6) + kt * C::scale_step) * 32;
                        tma_load_2d(tile.bScales[stage][br], &maps.bScales, 0, bScaleBase + sRow, &tile.full[stage]);
                    }
                    if (readScales) {
                        tma_load_2d(tile.aScales[sSlot], &maps.aScales,
                                    (kt / C::scale_pack_steps) * 16, packed, &tile.full[stage]);
                    }
                }
            }
            ++epoch;
            continue;
        }

        const int cw = warp - 1;
        const int ctid = tid - 32;
        constexpr int cThreads = C::warps * 32;
        if constexpr (!C::gate) {
            for (int c = ctid; c < cols; c += cThreads) {
                const int a = g.assignments[packed + c];
                tile.tokens[c] = a / C::topk;
                tile.weights[c] = topkScores[a];
            }
            asm volatile("bar.sync 1, %0;" :: "r"(cThreads) : "memory");
        }

        const int wm = cw / C::row_warps;
        const int wn = cw % C::row_warps;
        const int colBegin = wm * C::warp_cols;

        float acc[C::mmas_m][C::branches][C::mmas_n][4];
#pragma unroll
        for (int m = 0; m < C::mmas_m; ++m)
#pragma unroll
            for (int br = 0; br < C::branches; ++br)
#pragma unroll
                for (int n = 0; n < C::mmas_n; ++n)
                    acc[m][br][n][0] = acc[m][br][n][1] = acc[m][br][n][2] = acc[m][br][n][3] = 0.0f;

#pragma unroll 1
        for (int kt = 0; kt < C::steps; ++kt) {
            const int step = epoch * C::steps + kt;
            const int stage = step % C::stages;
            const int sSlot = (step / C::scale_pack_steps) % C::stages;
            const int phase = (step / C::stages) & 1;
            mbarrier_wait(&tile.full[stage], phase);
            if (colBegin < cols) {
#pragma unroll
                for (int half = 0; half < C::scale_step; ++half) {
                    uint32_t aReg[C::mmas_m][4], aSc[C::mmas_m];
                    const int scIdx = (kt % C::scale_pack_steps) * C::scale_step + half;
#pragma unroll
                    for (int m = 0; m < C::mmas_m; ++m) {
                        const int base = colBegin + m * 16;
                        if (base >= cols) continue;
                        ldmatrix_x4(aReg[m][0], aReg[m][1], aReg[m][2], aReg[m][3],
                                    tile.a[stage] + swizzle_off<C>(base + a_row, half * 32 + a_byte));
                        aSc[m] = tile.aScales[sSlot][base + a_scale_row][scIdx];
                    }
#pragma unroll
                    for (int br = 0; br < C::branches; ++br) {
                        auto loadB = [&](int n) -> uint3 {
                            const int fBase = wn * C::warp_feats + n * 8;
                            uint32_t b0, b1;
                            ldmatrix_x2(b0, b1,
                                        tile.b[stage][br] + swizzle_off<C>(fBase + b_row, half * 32 + b_byte));
                            const int rLoc = (rowBegin & 127) + fBase + b_scale_row;
                            const uint32_t bSc = tile.bScales[stage][br][(half * 32 + (rLoc & 31)) * 4 + (rLoc >> 5)];
                            return make_uint3(b0, b1, bSc);
                        };
                        uint3 wCur = loadB(0);
#pragma unroll
                        for (int n = 0; n < C::mmas_n; ++n) {
                            const uint3 wUse = wCur;
                            if (n + 1 < C::mmas_n) wCur = loadB(n + 1);
#pragma unroll
                            for (int m = 0; m < C::mmas_m; ++m) {
                                if (colBegin + m * 16 >= cols) continue;
                                auto &d = acc[m][br][n];
                                mma_nvfp4_e4m3(d[0], d[1], d[2], d[3],
                                               aReg[m][0], aReg[m][1], aReg[m][2], aReg[m][3],
                                               wUse.x, wUse.y, aSc[m], wUse.z);
                            }
                        }
                    }
                }
            }
            __syncwarp();
            if (lane == 0) mbarrier_arrive(&tile.empty[stage]);
        }
        ++epoch;

        if constexpr (C::gate) {
            if (colBegin < cols) {
                const float gGlob = gateGlobal[e];
                const float uGlob = upGlobal[e];
                const int featBase = rowBegin + wn * C::warp_feats;
                const int grpLane = lane & 3;
                const int tokOff = lane >> 2;
#pragma unroll
                for (int m = 0; m < C::mmas_m; ++m) {
                    const int c0 = colBegin + m * 16 + tokOff;
                    const int c1 = c0 + 8;
                    const float rs0 = (c0 < cols) ? __ldg(packedRowScale + packed + c0) : 0.0f;
                    const float rs1 = (c1 < cols) ? __ldg(packedRowScale + packed + c1) : 0.0f;
                    const float gS0 = rs0 * gGlob, uS0 = rs0 * uGlob;
                    const float gS1 = rs1 * gGlob, uS1 = rs1 * uGlob;
#pragma unroll
                    for (int n = 0; n < C::mmas_n; n += 2) {
                        auto siluMul = [&](float gv, float uv) -> float {
                            if (swigluLimit > 0.0f) {
                                gv = fminf(gv, swigluLimit);
                                uv = fmaxf(-swigluLimit, fminf(uv, swigluLimit));
                            }
                            float th;
                            asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(gv * 0.5f));
                            return gv * fmaf(th, 0.5f, 0.5f) * uv;
                        };
                        auto emit16 = [&](int cIdx, float gS, float uS, int pOff) {
                            const bool live = (cIdx < cols);
                            float2 a = live ? make_float2(
                                siluMul(acc[m][0][n + 0][pOff + 0] * gS, acc[m][1][n + 0][pOff + 0] * uS),
                                siluMul(acc[m][0][n + 0][pOff + 1] * gS, acc[m][1][n + 0][pOff + 1] * uS))
                                : make_float2(0.0f, 0.0f);
                            float2 b = live ? make_float2(
                                siluMul(acc[m][0][n + 1][pOff + 0] * gS, acc[m][1][n + 1][pOff + 0] * uS),
                                siluMul(acc[m][0][n + 1][pOff + 1] * gS, acc[m][1][n + 1][pOff + 1] * uS))
                                : make_float2(0.0f, 0.0f);
                            float lg = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
                            lg = fmaxf(lg, __shfl_xor_sync(0xffffffff, lg, 1));
                            lg = fmaxf(lg, __shfl_xor_sync(0xffffffff, lg, 2));
                            const uint8_t sc = encode_e4m3_scale(lg, kProductDivisor);
                            uint8_t qa = 0, qb = 0;
                            if (sc != 0) {
                                const float inv = __fdiv_rn(kProductDivisor, decode_e4m3(sc));
                                qa = quant_pair_e2m1(a, inv);
                                qb = quant_pair_e2m1(b, inv);
                            }
                            uint32_t pair = (uint32_t(qa) | (uint32_t(qb) << 16)) << ((grpLane & 1) * 8);
                            pair |= __shfl_xor_sync(0xffffffff, pair, 1);
                            const uint32_t other = __shfl_xor_sync(0xffffffff, pair, 2);
                            if (live && grpLane == 0) {
                                const uint32_t lo = (pair & 0xffffu) | (other << 16);
                                const uint32_t hi = (pair >> 16) | (other & 0xffff0000u);
                                const int grp = (featBase + n * 8) >> 4;
                                const size_t pIdx = size_t(packed + cIdx) * (C::inter >> 4) + grp;
                                reinterpret_cast<uint2 *>(prodCodes)[pIdx] = make_uint2(lo, hi);
                                prodScales[pIdx] = sc;
                            }
                        };
                        emit16(c0, gS0, uS0, 0);
                        emit16(c1, gS1, uS1, 2);
                    }
                }
            }
        } else {
            if (colBegin < cols) {
                const float dFactor = kInvProductDivisor * gateGlobal[e];
                const int featBase = rowBegin + wn * C::warp_feats;
                float *wBuf = epiScratch + cw * (C::epi_cols * C::epi_stride);
                if constexpr (C::epi_cols == 8) {
#pragma unroll
                    for (int m = 0; m < C::mmas_m; ++m) {
                        const int base = colBegin + m * 16;
#pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            const int fCol = lane >> 2;
                            const int col = base + p * 8 + fCol;
                            const float w = (col < cols) ? (tile.weights[col] * dFactor) : 0.0f;
#pragma unroll
                            for (int n = 0; n < C::mmas_n; ++n) {
                                float2 v = make_float2(acc[m][0][n][p * 2] * w, acc[m][0][n][p * 2 + 1] * w);
                                *reinterpret_cast<float2 *>(wBuf + fCol * C::epi_stride + n * 8 + (lane & 3) * 2) = v;
                            }
                            __syncwarp();
                            constexpr int vecs = C::warp_feats / 4;
#pragma unroll
                            for (int idx = lane; idx < 8 * vecs; idx += 32) {
                                const int lc = idx / vecs;
                                const int fr = (idx % vecs) * 4;
                                const int oc = base + p * 8 + lc;
                                if (oc < cols) {
                                    float4 val = *reinterpret_cast<const float4 *>(wBuf + lc * C::epi_stride + fr);
                                    const int tok = tile.tokens[oc];
                                    red_add_v4_f32(outF32 + size_t(tok) * C::hidden + featBase + fr,
                                                   val.x, val.y, val.z, val.w);
                                }
                            }
                            __syncwarp();
                        }
                    }
                } else {
#pragma unroll
                    for (int m = 0; m < C::mmas_m; ++m) {
                        const int base = colBegin + m * 16;
#pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            const int fCol = (lane >> 2) + p * 8;
                            const int col = base + fCol;
                            const float w = (col < cols) ? (tile.weights[col] * dFactor) : 0.0f;
#pragma unroll
                            for (int n = 0; n < C::mmas_n; ++n) {
                                float2 v = make_float2(acc[m][0][n][p * 2] * w, acc[m][0][n][p * 2 + 1] * w);
                                *reinterpret_cast<float2 *>(wBuf + fCol * C::epi_stride + n * 8 + (lane & 3) * 2) = v;
                            }
                        }
                        __syncwarp();
                        constexpr int vecs = C::warp_feats / 4;
#pragma unroll
                        for (int idx = lane; idx < 16 * vecs; idx += 32) {
                            const int lc = idx / vecs;
                            const int fr = (idx % vecs) * 4;
                            const int oc = base + lc;
                            if (oc < cols) {
                                float4 val = *reinterpret_cast<const float4 *>(wBuf + lc * C::epi_stride + fr);
                                const int tok = tile.tokens[oc];
                                red_add_v4_f32(outF32 + size_t(tok) * C::hidden + featBase + fr,
                                               val.x, val.y, val.z, val.w);
                            }
                        }
                        __syncwarp();
                    }
                }
            }
            asm volatile("bar.sync 1, %0;" :: "r"(cThreads) : "memory");
        }
    }
#endif
}

using GateC128 = TmaCfg<2048, 512, 8, true,  128,  64, 128, 2, 2, 4, 2>;
using DownC128 = TmaCfg<2048, 512, 8, false, 128, 128, 256, 2, 4, 2, 1>;
using GateC64  = TmaCfg<2048, 512, 8, true,   64,  64, 128, 3, 2, 2, 2>;
using DownC64  = TmaCfg<2048, 512, 8, false,  64, 128, 128, 2, 4, 2, 2>;
using GateC32  = TmaCfg<2048, 512, 8, true,   32,  64, 128, 2, 2, 1, 2>;
using DownC32  = TmaCfg<2048, 512, 8, false,  32, 128, 128, 2, 4, 1, 2>;

template <class C>
constexpr int KernelSmemBytes() {
    constexpr size_t base = (sizeof(TmaSmem<C>) + 15u) & ~size_t(15u);
    return int(base) + (C::gate ? 0 : int(C::warps * C::epi_cols * C::epi_stride * sizeof(float)));
}

static bool MakeMap2D(CUtensorMap &m, const void *ptr, uint64_t cols, uint64_t rows,
                      uint32_t boxCols, uint32_t boxRows,
                      CUtensorMapSwizzle swizzle,
                      CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_NONE) {
    uint64_t dims[2] = {cols, rows};
    uint64_t strides[1] = {cols};
    uint32_t box[2] = {boxCols, boxRows};
    uint32_t step[2] = {1, 1};
    return cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void *>(ptr),
                                  dims, strides, box, step,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <class C>
static bool LaunchTmaStage(
        const void *aCodes, const void *aScales,
        const void *bCodes, const void *bScales,
        RouteGroups g, const float *gGlob, const float *uGlob,
        const float *rowSc, const float *scores,
        uint8_t *prodCodes, uint8_t *prodScales, float *outF32,
        int aRows, int experts, int sms, float limit, cudaStream_t stream) {
    constexpr auto sw = (C::step_k == 128) ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
    constexpr auto l2 = C::gate ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE;
    TmaMaps maps{};
    if (!MakeMap2D(maps.aCodes, aCodes, C::k / 2, aRows, C::code_bytes, C::cols, sw) ||
        !MakeMap2D(maps.bCodes, bCodes, C::k / 2, uint64_t(experts) * C::rows * C::branches, C::code_bytes, C::feats, sw, l2) ||
        !MakeMap2D(maps.aScales, aScales, C::a_scale_stride, aRows, 16, C::cols, CU_TENSOR_MAP_SWIZZLE_NONE) ||
        !MakeMap2D(maps.bScales, bScales, 16, uint64_t(experts) * ((C::rows * C::branches) / 128) * (C::k / 64) * 32,
                   16, C::scale_box_rows, CU_TENSOR_MAP_SWIZZLE_NONE, l2)) {
        return false;
    }
    const int smem = KernelSmemBytes<C>();
    const int grid = sms * C::blocks_per_sm;
    TmaNvfp4MoeKernel<C><<<grid, C::threads, smem, stream>>>(
        maps, g, gGlob, uGlob, rowSc, scores, prodCodes, prodScales, outF32, limit);
    return cudaPeekAtLastError() == cudaSuccess;
}

struct DeviceWorkspace {
    int maxRoutes = 0;
    int *hist = nullptr;
    int *counts = nullptr;
    int *offsets = nullptr;
    int *cursors = nullptr;
    int *assignments = nullptr;
    int *packedOf = nullptr;
    int *jobExperts = nullptr;
    int *jobCols = nullptr;
    int *numJobs = nullptr;
    float *rowScale = nullptr;
    uint8_t *inCodes = nullptr;
    uint8_t *inScales = nullptr;
    uint8_t *prodCodes = nullptr;
    uint8_t *prodScales = nullptr;

    void Release() {
        auto rel = [](auto *&p) { if (p) { cudaFree(p); p = nullptr; } };
        rel(hist); rel(counts); rel(offsets); rel(cursors);
        rel(assignments); rel(packedOf); rel(jobExperts); rel(jobCols); rel(numJobs);
        rel(rowScale); rel(inCodes); rel(inScales); rel(prodCodes); rel(prodScales);
        maxRoutes = 0;
    }

    ~DeviceWorkspace() { Release(); }

    bool Ensure(int routes) {
        if (routes <= maxRoutes) return true;
        Release();
        const int cap = std::max(routes, 4096 * 8);
        bool ok =
            cudaMalloc(&hist, size_t(kHistBlocks) * kMaxExperts * sizeof(int)) == cudaSuccess &&
            cudaMalloc(&counts, size_t(kMaxExperts) * sizeof(int)) == cudaSuccess &&
            cudaMalloc(&offsets, size_t(kMaxExperts + 1) * sizeof(int)) == cudaSuccess &&
            cudaMalloc(&cursors, size_t(kMaxExperts) * sizeof(int)) == cudaSuccess &&
            cudaMalloc(&assignments, size_t(cap) * sizeof(int)) == cudaSuccess &&
            cudaMalloc(&packedOf, size_t(cap) * sizeof(int)) == cudaSuccess &&
            cudaMalloc(&jobExperts, size_t(cap / 16 + kMaxExperts) * sizeof(int)) == cudaSuccess &&
            cudaMalloc(&jobCols, size_t(cap / 16 + kMaxExperts) * sizeof(int)) == cudaSuccess &&
            cudaMalloc(&numJobs, sizeof(int)) == cudaSuccess &&
            cudaMalloc(&rowScale, size_t(cap) * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&inCodes, size_t(cap) * (2048 / 2)) == cudaSuccess &&
            cudaMalloc(&inScales, size_t(cap) * (2048 / 16)) == cudaSuccess &&
            cudaMalloc(&prodCodes, size_t(cap) * (512 / 2)) == cudaSuccess &&
            cudaMalloc(&prodScales, size_t(cap) * (512 / 16)) == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
            Release();
            return false;
        }
        maxRoutes = cap;
        return true;
    }

    RouteGroups Groups() const {
        return {counts, offsets, cursors, assignments, packedOf, jobExperts, jobCols, numJobs};
    }
};

static std::mutex gWorkspaceMutex;
static std::map<int, DeviceWorkspace> gWorkspaces;

} // namespace

bool Supported(int device) {
    static std::mutex mu;
    static std::map<int, bool> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(device);
    if (it != cache.end()) return it->second;

    cudaDeviceProp prop{};
    int maxOptin = 0;
    bool ok = cudaGetDeviceProperties(&prop, device) == cudaSuccess &&
              prop.major == 12 &&
              cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess &&
              maxOptin >= KernelSmemBytes<DownC128>();
    auto prep = [&](auto fn, int smem) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess ||
            (attr.ptxVersion ? attr.ptxVersion : attr.binaryVersion) < 120 ||
            cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaGetLastError();
        return true;
    };
    if (ok) {
        ok = prep(TmaNvfp4MoeKernel<GateC128>, KernelSmemBytes<GateC128>()) &&
             prep(TmaNvfp4MoeKernel<DownC128>, KernelSmemBytes<DownC128>()) &&
             prep(TmaNvfp4MoeKernel<GateC64>,  KernelSmemBytes<GateC64>()) &&
             prep(TmaNvfp4MoeKernel<DownC64>,  KernelSmemBytes<DownC64>()) &&
             prep(TmaNvfp4MoeKernel<GateC32>,  KernelSmemBytes<GateC32>()) &&
             prep(TmaNvfp4MoeKernel<DownC32>,  KernelSmemBytes<DownC32>());
    }
    cache[device] = ok;
    return ok;
}

bool SwizzleExpertScales(const uint8_t *src, uint8_t *dst, int rows, int k, void *streamPtr) {
    cudaStream_t stream = static_cast<cudaStream_t>(streamPtr);
    if (!src || !dst || rows <= 0 || (rows % 128) != 0 || k <= 0 || (k % 64) != 0) return false;
    const int k64 = k >> 6;
    const size_t total = size_t(rows) * k64;
    SwizzleSingleExpertScalesKernel<<<(total + 255) / 256, 256, 0, stream>>>(
        reinterpret_cast<const uint32_t *>(src), reinterpret_cast<uint32_t *>(dst), rows, k64);
    return cudaPeekAtLastError() == cudaSuccess;
}

bool ExecutePrefill(const PrefillParams &p) {
    const auto &w = p.weights;
    if (!Supported(p.device) || !w.gateUpCodes || !w.gateUpScales || !w.gateGlobal ||
        !w.upGlobal || !w.downCodes || !w.downScales || !w.downGlobal ||
        !p.input || !p.indices || !p.scores || !p.output ||
        w.hidden != 2048 || w.intermediate != 512 || p.topk != 8 ||
        w.experts <= 0 || w.experts > kMaxExperts || p.batch < 256 || p.sms <= 0 ||
        (reinterpret_cast<uintptr_t>(p.output) & 15u) != 0u ||
        (p.shared && (reinterpret_cast<uintptr_t>(p.shared) & 15u) != 0u)) {
        return false;
    }

    const int maxSliceBatch = std::min(p.batch, kMaxSliceBatch);
    const int maxSliceRoutes = maxSliceBatch * p.topk;
    DeviceWorkspace *ws = nullptr;
    {
        std::lock_guard<std::mutex> lock(gWorkspaceMutex);
        ws = &gWorkspaces[p.device];
        if (!ws->Ensure(maxSliceRoutes)) return false;
    }

    bool joined = false;
    const RouteGroups g = ws->Groups();
    for (int sliceStart = 0; sliceStart < p.batch; sliceStart += kMaxSliceBatch) {
        const int sliceBatch = std::min(kMaxSliceBatch, p.batch - sliceStart);
        const int sliceRoutes = sliceBatch * p.topk;
        const int avgRoutes = sliceRoutes / w.experts;
        const int cols = (avgRoutes >= 100) ? 128 : (avgRoutes >= 40 ? 64 : 32);

        const int32_t *sliceIdx = p.indices + size_t(sliceStart) * p.topk;
        const float *sliceScores = p.scores + size_t(sliceStart) * p.topk;
        const void *sliceIn = p.floatInput
            ? static_cast<const void *>(static_cast<const float *>(p.input) + size_t(sliceStart) * w.hidden)
            : static_cast<const void *>(static_cast<const half *>(p.input) + size_t(sliceStart) * w.hidden);
        const void *sliceShared = nullptr;
        if (p.shared) {
            sliceShared = p.sharedGate
                ? static_cast<const void *>(static_cast<const half *>(p.shared) + size_t(sliceStart) * w.hidden)
                : static_cast<const void *>(static_cast<const float *>(p.shared) + size_t(sliceStart) * w.hidden);
        }
        const half *sliceGate = p.sharedGate
            ? (static_cast<const half *>(p.sharedGate) + sliceStart) : nullptr;
        float *sliceOut = p.output + size_t(sliceStart) * w.hidden;

        CountRoutesHistKernel<<<kHistBlocks, kMaxExperts, 0, static_cast<cudaStream_t>(p.stream)>>>(
            sliceIdx, ws->hist, sliceRoutes, w.experts);
        ScanRoutesJobsKernel<<<1, kMaxExperts, 0, static_cast<cudaStream_t>(p.stream)>>>(
            ws->hist, g, w.experts, cols);
        PackRoutesKernel<<<(sliceRoutes + 255) / 256, 256, 0, static_cast<cudaStream_t>(p.stream)>>>(
            sliceIdx, g, sliceRoutes);

        if (!joined && p.beforeOutputWrite) {
            joined = true;
            p.beforeOutputWrite();
        }

        const bool streamOut = (sliceBatch >= 4096);
        if (p.floatInput) {
            if (streamOut) {
                PrepareA4InputAndSharedKernel<2048, 8, true, true><<<sliceBatch, 128, 0, static_cast<cudaStream_t>(p.stream)>>>(
                    sliceIn, sliceShared, sliceGate, ws->packedOf,
                    ws->inCodes, ws->inScales, ws->rowScale, sliceOut, sliceBatch);
            } else {
                PrepareA4InputAndSharedKernel<2048, 8, true, false><<<sliceBatch, 128, 0, static_cast<cudaStream_t>(p.stream)>>>(
                    sliceIn, sliceShared, sliceGate, ws->packedOf,
                    ws->inCodes, ws->inScales, ws->rowScale, sliceOut, sliceBatch);
            }
        } else {
            if (streamOut) {
                PrepareA4InputAndSharedKernel<2048, 8, false, true><<<sliceBatch, 128, 0, static_cast<cudaStream_t>(p.stream)>>>(
                    sliceIn, sliceShared, sliceGate, ws->packedOf,
                    ws->inCodes, ws->inScales, ws->rowScale, sliceOut, sliceBatch);
            } else {
                PrepareA4InputAndSharedKernel<2048, 8, false, false><<<sliceBatch, 128, 0, static_cast<cudaStream_t>(p.stream)>>>(
                    sliceIn, sliceShared, sliceGate, ws->packedOf,
                    ws->inCodes, ws->inScales, ws->rowScale, sliceOut, sliceBatch);
            }
        }
        if (cudaPeekAtLastError() != cudaSuccess) return false;

        bool ok = false;
        if (cols == 128) {
            ok = LaunchTmaStage<GateC128>(
                     ws->inCodes, ws->inScales, w.gateUpCodes, w.gateUpScales,
                     g, w.gateGlobal, w.upGlobal, ws->rowScale, sliceScores,
                     ws->prodCodes, ws->prodScales, sliceOut,
                     ws->maxRoutes, w.experts, p.sms, p.swigluLimit, static_cast<cudaStream_t>(p.stream)) &&
                 LaunchTmaStage<DownC128>(
                     ws->prodCodes, ws->prodScales, w.downCodes, w.downScales,
                     g, w.downGlobal, nullptr, nullptr, sliceScores,
                     nullptr, nullptr, sliceOut,
                     ws->maxRoutes, w.experts, p.sms, 0.0f, static_cast<cudaStream_t>(p.stream));
        } else if (cols == 64) {
            ok = LaunchTmaStage<GateC64>(
                     ws->inCodes, ws->inScales, w.gateUpCodes, w.gateUpScales,
                     g, w.gateGlobal, w.upGlobal, ws->rowScale, sliceScores,
                     ws->prodCodes, ws->prodScales, sliceOut,
                     ws->maxRoutes, w.experts, p.sms, p.swigluLimit, static_cast<cudaStream_t>(p.stream)) &&
                 LaunchTmaStage<DownC64>(
                     ws->prodCodes, ws->prodScales, w.downCodes, w.downScales,
                     g, w.downGlobal, nullptr, nullptr, sliceScores,
                     nullptr, nullptr, sliceOut,
                     ws->maxRoutes, w.experts, p.sms, 0.0f, static_cast<cudaStream_t>(p.stream));
        } else {
            ok = LaunchTmaStage<GateC32>(
                     ws->inCodes, ws->inScales, w.gateUpCodes, w.gateUpScales,
                     g, w.gateGlobal, w.upGlobal, ws->rowScale, sliceScores,
                     ws->prodCodes, ws->prodScales, sliceOut,
                     ws->maxRoutes, w.experts, p.sms, p.swigluLimit, static_cast<cudaStream_t>(p.stream)) &&
                 LaunchTmaStage<DownC32>(
                     ws->prodCodes, ws->prodScales, w.downCodes, w.downScales,
                     g, w.downGlobal, nullptr, nullptr, sliceScores,
                     nullptr, nullptr, sliceOut,
                     ws->maxRoutes, w.experts, p.sms, 0.0f, static_cast<cudaStream_t>(p.stream));
        }
        if (!ok) return false;
    }
    return true;
}

} // namespace fastllm::cuda::nvfp4_tma_moe
