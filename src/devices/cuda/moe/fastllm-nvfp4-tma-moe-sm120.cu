#include "fastllm-nvfp4-s884-prefill.h"
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-graph-workspace.h"

#include "../linear/fastllm-compact-nvfp4-gemv.cuh"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <type_traits>

namespace fastllm::cuda::nvfp4_tma_moe {
namespace {

constexpr int kHistBlocks = 64;
constexpr int kMaxExperts = 256;
constexpr int kMaxSliceBatch = 8192;
constexpr int kStreamedInputMinRows = 4096;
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

__device__ __forceinline__ void tma_load_record(void *dst, const CUtensorMap *map, int x, int y, int slot, uint64_t *bar) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3, %4}], [%5];\n"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(x), "r"(y), "r"(slot), "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void load_packed_tile(void *dst, const void *src, int bytes, uint64_t *bar) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}

// S884 stores eight E2M1 values in even-then-odd order. Apply that permutation
// once to A within each scale group so all experts can use B without repacking.
__device__ __forceinline__ uint32_t packed_order(uint32_t x) {
    const uint32_t t = ((x >> 4) ^ x) & 0x00f000f0u;
    x ^= t ^ (t << 4);
    return __byte_perm(x, 0, 0x3120);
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
    int *assignments; // [routes] packed -> original route id
    int *packedOf;    // [routes] original route id -> packed pos
    int *jobExperts;  // [maxJobs]
    int *jobCols;     // [maxJobs]
    int *numJobs;     // [1]
    int *workCursor;  // [1] atomic dynamic task counter (reset per slice)
};

template <typename Kernel, typename... Args>
static inline void LaunchMoePdl(Kernel fn, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, bool pdl, Args... args) {
#if CUDART_VERSION >= 12000
    if (pdl) {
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
        cudaLaunchKernelEx(&cfg, fn, args...);
        return;
    }
#else
    (void)pdl;
#endif
    fn<<<grid, block, smem, stream>>>(args...);
}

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
    if (tid < experts) hist[blockIdx.x * experts + tid] = sh[tid];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ void ScanRoutesJobsKernel(int *__restrict__ hist, RouteGroups g,
                                     int experts, int columns) {
    __shared__ int sCount[kMaxExperts], sOff[kMaxExperts], sJobs[kMaxExperts], sJobOff[kMaxExperts];
    const int e = threadIdx.x;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaGridDependencySynchronize();
#endif
    int c = 0;
    if (e < experts) {
        for (int b = 0; b < kHistBlocks; ++b) {
            int &offset = hist[b * experts + e];
            const int count = offset;
            offset = c;
            c += count;
        }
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
        if (g.workCursor) *g.workCursor = 0;
    }
    __syncthreads();
    if (e < experts) {
        g.counts[e] = c;
        g.offsets[e] = sOff[e];
        int jb = sJobOff[e];
        for (int k = 0; k < j; ++k) {
            g.jobExperts[jb + k] = e;
            g.jobCols[jb + k] = k * columns;
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Each warp owns a contiguous range of routes, already exclusive-scanned per
// expert. The resulting packed row is independent of CTA scheduling.
__global__ void PackRoutesKernel(const int *indices, const int *hist, RouteGroups g, int routes, int experts) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __shared__ int cursor[kMaxExperts];
    const int lane = threadIdx.x;
#if __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaGridDependencySynchronize();
#endif
    for (int e = lane; e < experts; e += 32)
        cursor[e] = g.offsets[e] + hist[blockIdx.x * experts + e];
    __syncwarp();
    const int chunk = (routes + kHistBlocks - 1) / kHistBlocks;
    const int start = blockIdx.x * chunk;
    const int end = min(routes, start + chunk);
    for (int base = start; base < end; base += 32) {
        const int r = base + lane;
        const int e = r < end ? indices[r] : -1;
        const unsigned active = __ballot_sync(0xffffffffu, unsigned(e) < unsigned(experts));
        if (active & (1u << lane)) {
            const unsigned peers = __match_any_sync(active, e);
            const int leader = __ffs(peers) - 1;
            int offset = 0;
            if (lane == leader) {
                offset = cursor[e];
                cursor[e] = offset + __popc(peers);
            }
            const int pos = __shfl_sync(peers, offset, leader) + __popc(peers & ((1u << lane) - 1));
            g.assignments[pos] = r;
            g.packedOf[r] = pos;
        }
        __syncwarp();
    }
#endif
}

template <int H, int TopK, bool FloatInput, bool LargeSlice, bool Packed>
__global__ void PrepareA4InputKernel(
        const void *__restrict__ x,
        const int *__restrict__ packedOf,
        uint8_t *__restrict__ outCodes,
        uint8_t *__restrict__ outScales,
        float *__restrict__ outRowScale,
            int tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    constexpr int Groups = H / 16; // 128
    const int tok = blockIdx.x;
    if (tok >= tokens) return;
    const int tid = threadIdx.x; // 0..127

    static_assert(Groups == 128);
    float4 vals[4];
    float gPeak[4];
    float threadPeak = 0.0f;
    if constexpr (FloatInput) {
        const float4 *xBase = reinterpret_cast<const float4 *>(static_cast<const float *>(x) + size_t(tok) * H);
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            float4 f;
            asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                         : "=f"(f.x), "=f"(f.y), "=f"(f.z), "=f"(f.w)
                         : "l"(xBase + pass * 128 + tid));
            vals[pass] = f;
            float lp = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
            lp = fmaxf(lp, __shfl_xor_sync(0xffffffffu, lp, 1));
            lp = fmaxf(lp, __shfl_xor_sync(0xffffffffu, lp, 2));
            gPeak[pass] = lp;
            threadPeak = fmaxf(threadPeak, lp);
        }
    } else {
        const uint2 *xBase = reinterpret_cast<const uint2 *>(static_cast<const half *>(x) + size_t(tok) * H);
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const uint2 xu = __ldcs(xBase + pass * 128 + tid);
            const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&xu.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&xu.y));
            vals[pass] = make_float4(f0.x, f0.y, f1.x, f1.y);
            float lp = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            lp = fmaxf(lp, __shfl_xor_sync(0xffffffffu, lp, 1));
            lp = fmaxf(lp, __shfl_xor_sync(0xffffffffu, lp, 2));
            gPeak[pass] = lp;
            threadPeak = fmaxf(threadPeak, lp);
        }
    }

    float wPeak = threadPeak;
#pragma unroll
    for (int o = 16; o >= 4; o >>= 1) wPeak = fmaxf(wPeak, __shfl_xor_sync(0xffffffffu, wPeak, o));
    __shared__ float sPeaks[4];
    if ((tid & 31) == 0) sPeaks[tid >> 5] = wPeak;
    __syncthreads();
    const float rowPeak = fmaxf(fmaxf(sPeaks[0], sPeaks[1]), fmaxf(sPeaks[2], sPeaks[3]));
    const float rowScale = fmaxf(rowPeak * (1.0f / 1536.0f), 1e-6f);
    const float divisor = 1.0f / rowScale;

    __shared__ __align__(16) uint2 codes[Groups];
    __shared__ __align__(4) uint8_t scales[Groups];
    uint16_t *codes16 = reinterpret_cast<uint16_t *>(codes);
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const uint8_t sc = encode_e4m3_scale(gPeak[pass], divisor);
        uint16_t b01 = 0;
        if (sc != 0) {
            const float inv = __fdiv_rn(divisor, decode_e4m3(sc));
            const float q0 = vals[pass].x * inv, q1 = vals[pass].y * inv;
            const float q2 = vals[pass].z * inv, q3 = vals[pass].w * inv;
            asm volatile(
                "{\n"
                ".reg .b8 b0, b1;\n"
                "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
                "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
                "mov.b16 %0, {b0, b1};\n"
                "}\n"
                : "=h"(b01) : "f"(q0), "f"(q1), "f"(q2), "f"(q3));
        }
        codes16[pass * 128 + tid] = b01;
        if ((tid & 3) == 0) scales[pass * 32 + (tid >> 2)] = sc;
    }
    __syncthreads();
    if constexpr (Packed) {
        const uint2 pair = codes[tid];
        codes[tid] = make_uint2(packed_order(pair.x), packed_order(pair.y));
        __syncthreads();
    }
    if constexpr (LargeSlice) {
        reinterpret_cast<uint2 *>(outCodes + size_t(tok) * (H / 2))[tid] = codes[tid];
        if (tid < 32) {
            reinterpret_cast<uint32_t *>(outScales + size_t(tok) * Groups)[tid] =
                reinterpret_cast<const uint32_t *>(scales)[tid];
        }
        if (tid == 0) outRowScale[tok] = rowScale;
        return;
    }
    // Cooperate on one packed row per warp so both codes and scales use vector stores.
    const int lane = tid & 31;
#pragma unroll
    for (int slot = tid / 32; slot < TopK; slot += Groups / 32) {
        const int packed = packedOf[tok * TopK + slot];
        auto *dst = reinterpret_cast<uint4 *>(outCodes) + size_t(packed) * (Groups / 2);
        dst[lane] = reinterpret_cast<const uint4 *>(codes)[lane];
        dst[lane + 32] = reinterpret_cast<const uint4 *>(codes)[lane + 32];
        reinterpret_cast<uint32_t *>(outScales)[size_t(packed) * 32 + lane] =
            reinterpret_cast<const uint32_t *>(scales)[lane];
        if (lane == 0) outRowScale[packed] = rowScale;
    }
#endif
}

// Gather one token's codes per warp and write contiguous expert-major rows.
template<int H, int TopK>
__global__ void GatherA4ExpertRows(const uint4 *codes, const uint32_t *scales, const float *rowScale,
        const int *assignments, uint4 *packedCodes, uint32_t *packedScales, float *packedRowScale,
        int routes) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x & 31;
    if (row < routes) {
        const int tok = assignments[row] / TopK;
        constexpr int codeVectors = H / 2 / sizeof(uint4), scaleVectors = H / 16 / sizeof(uint32_t);
        static_assert(H % 64 == 0);
#pragma unroll
        for (int i = lane; i < codeVectors; i += 32)
            packedCodes[size_t(row) * codeVectors + i] = codes[size_t(tok) * codeVectors + i];
#pragma unroll
        for (int i = lane; i < scaleVectors; i += 32)
            packedScales[size_t(row) * scaleVectors + i] = scales[size_t(tok) * scaleVectors + i];
        if (lane == 0) packedRowScale[row] = rowScale[tok];
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    asm volatile("fence.proxy.async.global;" ::: "memory");
    __syncthreads();
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

struct alignas(128) TmaMaps {
    CUtensorMap aCodes, bCodes, aScales, bScales;
};

template <int H, int I, int TopK, bool Gate, int Cols, int Feats, int StepK, int Stages,
          int RowWarps, int TokWarps, int BlocksPerSm, bool AtomicDown = false,
          int Chunk = 2, bool DynWork = false>
struct TmaCfg {
    static constexpr int kChunk = Chunk;
    static constexpr bool dyn_work = DynWork;
    [[maybe_unused]] static constexpr int hidden = H, inter = I, topk = TopK;
    // Input FP4 codes are dead after gate/up: reuse their H/2 bytes per route.
    static constexpr int downStripWidth = H / (2 * sizeof(float));
    static constexpr bool gate = Gate, atomicDown = AtomicDown;
    static constexpr bool records = false;
    static_assert(!AtomicDown || !Gate);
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
    uint64_t dynReady[C::dyn_work ? 4 : 1], dynFree[C::dyn_work ? 4 : 1];
    int dynTask[C::dyn_work ? 4 : 1];
    int routeIds[C::gate ? 1 : C::cols];
    float weights[C::gate ? 1 : C::cols];
};

template <class C, bool Packed = false>
__global__ __launch_bounds__(C::threads, C::atomicDown ? 1 : C::blocks_per_sm)
void TmaNvfp4MoeKernel(
        const __grid_constant__ TmaMaps maps, const uint8_t *const *packedExperts,
        RouteGroups g,
        const float *__restrict__ gateGlobal,
        const float *__restrict__ upGlobal,
        const float *__restrict__ packedRowScale,
        const float *__restrict__ topkScores,
        uint8_t *__restrict__ prodCodes,
        uint8_t *__restrict__ prodScales,
        float *__restrict__ outF32,
        float swigluLimit, int firstFeature, int tokens, RecordLayout records) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    extern __shared__ __align__(1024) uint8_t smemRaw[];
    auto &tile = *reinterpret_cast<TmaSmem<C> *>(smemRaw);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < C::stages; ++s) {
            mbarrier_init(&tile.full[s], 1);
            mbarrier_init(&tile.empty[s], C::warps);
        }
        if constexpr (C::dyn_work) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                mbarrier_init(&tile.dynReady[s], 1);
                mbarrier_init(&tile.dynFree[s], C::warps);
            }
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaGridDependencySynchronize();
    asm volatile("fence.proxy.async.global;" ::: "memory");
#endif
    const int numJobs = *g.numJobs;
    // Once gate/up completes, each packed FP4 input row can hold this
    // many FP32 contributions. Process down in strips to reuse those rows.
    constexpr int stripWidth = C::downStripWidth;
    constexpr int rowTiles = (C::gate || C::atomicDown ? C::rows : stripWidth) / C::feats;
    static_assert(C::gate || (stripWidth % C::feats == 0 && C::hidden % stripWidth == 0));
    const int totalTasks = numJobs * rowTiles;

    int epoch = 0;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) * 8);
    const int a_byte = (lane >> 4) * 16;
    const int b_row = lane & 7;
    const int b_byte = ((lane >> 3) & 1) * 16;
    const int a_scale_row = ((lane & 1) * 8) + (lane >> 2);
    const int b_scale_row = lane >> 2;

    constexpr int kChunk = C::kChunk;
    int dynChunkBase = 0;
    for (int item = 0; ; ++item) {
        int task;
        if constexpr (C::dyn_work) {
            const int cIdx = item / kChunk;
            const int slot = cIdx & 3;
            if ((item % kChunk) == 0) {
                if (warp == 0) {
                    if (lane == 0) {
                        if (cIdx >= 4) mbarrier_wait(&tile.dynFree[slot], ((cIdx - 4) >> 2) & 1);
                        dynChunkBase = atomicAdd(g.workCursor, kChunk);
                        tile.dynTask[slot] = dynChunkBase;
                        mbarrier_arrive(&tile.dynReady[slot]);
                    }
                    dynChunkBase = __shfl_sync(0xffffffffu, dynChunkBase, 0);
                } else {
                    mbarrier_wait(&tile.dynReady[slot], (cIdx >> 2) & 1);
                    if (lane == 0) {
                        dynChunkBase = tile.dynTask[slot];
                        mbarrier_arrive(&tile.dynFree[slot]);
                    }
                    dynChunkBase = __shfl_sync(0xffffffffu, dynChunkBase, 0);
                }
            }
            task = dynChunkBase + (item % kChunk);
        } else {
            task = (blockIdx.x + (item / kChunk) * gridDim.x) * kChunk + (item % kChunk);
        }
        if (task >= totalTasks) break;
        const int j = task / rowTiles;
        int rt = task % rowTiles;
        const int e = g.jobExperts[j];
        int rel = g.jobCols[j];
        const int count = g.counts[e];
        if constexpr (C::atomicDown) {
            const int jobs = (count + C::cols - 1) / C::cols;
            const int index = (rel / C::cols) * rowTiles + rt;
            rt = index / jobs;
            rel = (index % jobs) * C::cols;
        }
        const int cols = min(C::cols, count - rel);
        const int packed = g.offsets[e] + rel;
        const int rowBegin = firstFeature + rt * C::feats;
        constexpr int expertRows = C::rows * C::branches;
        constexpr int weightBytes = expertRows * C::k / 2;
        constexpr int scaleBytes = expertRows * C::k / 16;
        const uint8_t *expert = Packed ? packedExperts[e] : nullptr;
        const int slot = C::records ? records.slots[e * records.keyStride] : e;
        auto globalScale = [&](int row) {
            const size_t pos = C::records ? size_t(slot) * (records.stride / sizeof(float)) : size_t(e);
            if constexpr (Packed) {
                const auto *scales = reinterpret_cast<const float *>(expert + weightBytes + scaleBytes);
                return scales[row / 32];
            } else if constexpr (C::gate) {
                return row >= C::rows ? upGlobal[pos] : gateGlobal[pos];
            } else {
                return gateGlobal[pos];
            }
        };

        if (warp == 0) {
            if (lane == 0) {
                const int bCodeBase = e * (C::rows * C::branches);
                const int bScaleBase = e * ((C::rows * C::branches) / 128) * (C::k / 64) * 32;
                constexpr uint32_t baseBytes = (C::cols + C::branches * C::feats) * C::code_bytes +
                                               C::branches * (Packed ? C::feats * C::step_k / 16 : C::scale_box_bytes);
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
                        if constexpr (Packed) {
                            // One contiguous strip of K for each group of 32 output features.
                            constexpr int bytes = 32 * C::code_bytes;
#pragma unroll
                            for (int t = 0; t < C::feats / 32; ++t) {
                                const int off = (r + t * 32) * (C::k / 2) + kt * bytes;
                                load_packed_tile(tile.b[stage][br] + t * bytes, expert + off, bytes, &tile.full[stage]);
                                load_packed_tile(tile.bScales[stage][br] + t * (bytes / 32),
                                                 expert + weightBytes + off / 8, bytes / 8, &tile.full[stage]);
                            }
                        } else if constexpr (C::records) {
                            tma_load_record(tile.b[stage][br], &maps.bCodes, kt * C::code_bytes, r, slot, &tile.full[stage]);
                            tma_load_record(tile.bScales[stage][br], &maps.bScales, kt * 16, r, slot, &tile.full[stage]);
                        } else {
                            tma_load_2d(tile.b[stage][br], &maps.bCodes, kt * C::code_bytes, bCodeBase + r, &tile.full[stage]);
                            const int sRow = ((r >> 7) * (C::k >> 6) + kt * C::scale_step) * 32;
                            tma_load_2d(tile.bScales[stage][br], &maps.bScales, 0, bScaleBase + sRow, &tile.full[stage]);
                        }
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
                tile.routeIds[c] = a;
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
                            if constexpr (Packed) {
                                static_assert(C::warp_feats == 32);
                                // The four consecutive words belong to rows r, r+8, r+16, r+24.
                                const int pair = wn * (C::step_k / 32) + 2 * half;
                                auto *b = reinterpret_cast<const uint32_t *>(tile.b[stage][br])
                                          + pair * 128 + (lane >> 2) * 16 + (lane & 3) * 4;
                                const auto *s = tile.bScales[stage][br] + pair * 16 + (lane >> 2) * 2;
                                const uint32_t s0 = __byte_perm(s[0], s[1], 0x40 + n * 0x11);
                                const uint32_t s1 = __byte_perm(s[16], s[17], 0x40 + n * 0x11);
                                return make_uint3(b[n], b[128 + n], __byte_perm(s0, s1, 0x5410));
                            }
                            const int fBase = wn * C::warp_feats + n * 8;
                            uint32_t b0, b1;
                            ldmatrix_x2(b0, b1,
                                        tile.b[stage][br] + swizzle_off<C>(fBase + b_row, half * 32 + b_byte));
                            const int rLoc = (rowBegin & 127) + fBase + b_scale_row;
                            const int scaleIndex = C::records ? (fBase + b_scale_row) * 4 + half :
                                (half * 32 + (rLoc & 31)) * 4 + (rLoc >> 5);
                            const uint32_t bSc = tile.bScales[stage][br][scaleIndex];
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
                const int featBase = rowBegin + wn * C::warp_feats;
                const float gGlob = globalScale(featBase);
                const float uGlob = globalScale(featBase + C::rows);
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
                                reinterpret_cast<uint2 *>(prodCodes)[pIdx] = Packed ?
                                    make_uint2(packed_order(lo), packed_order(hi)) : make_uint2(lo, hi);
                                prodScales[pIdx] = sc;
                            }
                        };
                        emit16(c0, gS0, uS0, 0);
                        emit16(c1, gS1, uS1, 2);
                    }
                }
            }
        } else if constexpr (C::atomicDown) {
            // Transpose the MMA fragment in warp-local shared memory so each
            // vector update covers four consecutive output features.
            constexpr int stride = C::warp_feats + 4;
            float *scratch = reinterpret_cast<float *>(smemRaw + sizeof(TmaSmem<C>)) + cw * 8 * stride;
            const int feature = rowBegin + wn * C::warp_feats;
            if (colBegin < cols) {
                const float scale = kInvProductDivisor * globalScale(feature);
#pragma unroll
                for (int m = 0; m < C::mmas_m; ++m) {
                    const int base = colBegin + m * 16;
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int hBase = base + half * 8;
                        const int r8 = lane >> 2;
                        const float factor = hBase + r8 < cols ? tile.weights[hBase + r8] * scale : 0.0f;
#pragma unroll
                        for (int n = 0; n < C::mmas_n; ++n) {
                            *reinterpret_cast<float2 *>(scratch + r8 * stride + n * 8 + (lane & 3) * 2) =
                                {acc[m][0][n][half * 2] * factor, acc[m][0][n][half * 2 + 1] * factor};
                        }
                        __syncwarp();
#pragma unroll
                        for (int i = lane; i < 8 * (C::warp_feats / 4); i += 32) {
                            const int row = i / (C::warp_feats / 4);
                            if (hBase + row < cols) {
                                const int col = (i % (C::warp_feats / 4)) * 4;
                                float4 v = *reinterpret_cast<float4 *>(scratch + row * stride + col);
                                const int token = tile.routeIds[hBase + row] / C::topk;
                                float *dst = outF32 + size_t(token) * C::hidden + feature + col;
                                asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" ::
                                    "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
                            }
                        }
                        __syncwarp();
                    }
                }
            }
            asm volatile("bar.sync 1, %0;" :: "r"(cThreads) : "memory");
        } else {
            if (colBegin < cols) {
                const float dFactor = kInvProductDivisor * globalScale(rowBegin + wn * C::warp_feats);
                const int featBase = rowBegin + wn * C::warp_feats;
                #pragma unroll
                for (int m = 0; m < C::mmas_m; ++m) {
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int col = colBegin + m * 16 + (lane >> 2) + r * 8;
                        if (col >= cols) continue;
                        const float factor = tile.weights[col] * dFactor;
                        const int route = tile.routeIds[col];
                        const size_t planeRow = size_t(route % C::topk) * tokens + route / C::topk;
                        float *dst = outF32 + planeRow * stripWidth + featBase - firstFeature + (lane & 3) * 2;
                        #pragma unroll
                        for (int n = 0; n < C::mmas_n; ++n)
                            *reinterpret_cast<float2 *>(dst + n * 8) = {acc[m][0][n][r * 2] * factor,
                                                                       acc[m][0][n][r * 2 + 1] * factor};
                    }
                }
            }
            asm volatile("bar.sync 1, %0;" :: "r"(cThreads) : "memory");
        }
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (C::gate) {
        asm volatile("fence.proxy.async.global;" ::: "memory");
        __syncthreads();
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
#endif
}

using GateC128 = TmaCfg<2048, 512, 8, true,  128,  64, 256, 2, 2, 4, 1, false, 2, false>;
using DownC128 = TmaCfg<2048, 512, 8, false, 128, 128, 256, 2, 4, 2, 1>;
// Tile geometry, within-expert scheduling and coalesced writeback follow nInfer:
// https://github.com/Neroued/ninfer/blob/main/src/ops/moe/kernels/cuda/block_scaled/nvfp4/tma.cuh (Apache-2.0).
using DownAtomic = TmaCfg<2048, 512, 8, false, 128, 128, 256, 2, 4, 2, 1, true, 1, true>;
using GateC64  = TmaCfg<2048, 512, 8, true,   64,  64, 128, 3, 2, 2, 2>;
using DownC64  = TmaCfg<2048, 512, 8, false,  64, 128, 128, 2, 4, 2, 2>;
using GateC32  = TmaCfg<2048, 512, 8, true,   32,  64, 128, 2, 2, 1, 2>;
using DownC32  = TmaCfg<2048, 512, 8, false,  32, 128, 128, 2, 4, 1, 2>;

// The compact cache stores scales in row-major order. A K=256 tile
// transfers exactly 16 scale bytes per output feature, with no repack.
template<class C>
struct RecordStage : C {
    static_assert(C::step_k == 256);
    static constexpr bool records = true;
    static constexpr int scale_box_rows = C::feats;
    static constexpr int scale_box_bytes = 16 * scale_box_rows;
};

template <class C>
constexpr int KernelSmemBytes() {
    constexpr size_t scratch = C::atomicDown ? C::warps * 8 * (C::warp_feats + 4) * sizeof(float) : 0;
    return (sizeof(TmaSmem<C>) + scratch + 15u) & ~size_t(15u);
}

static bool MakeTensorMap(CUtensorMap &m, const void *ptr, uint64_t cols, uint64_t rows,
                      uint32_t boxCols, uint32_t boxRows,
                      CUtensorMapSwizzle swizzle,
                      CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_NONE, RecordLayout records = {}) {
    uint64_t dims[3] = {cols, rows, uint64_t(records.count)};
    uint64_t strides[2] = {cols, records.stride};
    uint32_t box[3] = {boxCols, boxRows, 1};
    uint32_t step[3] = {1, 1, 1};
    return cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, records.slots ? 3 : 2, const_cast<void *>(ptr),
                                  dims, strides, box, step,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, l2,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template <class C>
__global__ void WriteExpertOutput(const float4 *partials, float4 *output, int firstFeature, int tokens, const void *shared, const half *gate) {
    constexpr int vectors = (C::atomicDown ? C::hidden : C::downStripWidth) / 4;
    const int token = (blockIdx.x * blockDim.x + threadIdx.x) / vectors;
    const int v = (blockIdx.x * blockDim.x + threadIdx.x) % vectors;
    if (token >= tokens) return;
    const size_t idx = size_t(token) * (C::hidden / 4) + firstFeature / 4 + v;
    float4 *dst = output + idx;
    float4 sum{};
    if (shared && gate) {
        const uint2 bits = static_cast<const uint2 *>(shared)[idx];
        const float2 a = __half22float2(*reinterpret_cast<const half2 *>(&bits.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2 *>(&bits.y));
        const float weight = 1.0f / (1.0f + expf(-__half2float(gate[token])));
        sum = {__fmul_rn(a.x, weight), __fmul_rn(a.y, weight), __fmul_rn(b.x, weight), __fmul_rn(b.y, weight)};
    } else if (shared) {
        sum = static_cast<const float4 *>(shared)[idx];
    }
#pragma unroll
    for (int k = 0; k < (C::atomicDown ? 0 : C::topk); ++k) {
        const float4 p = partials[(size_t(k) * tokens + token) * vectors + v];
        sum.x += p.x;
        sum.y += p.y;
        sum.z += p.z;
        sum.w += p.w;
    }
    *dst = sum;
}

template <class C, bool Packed = false>
static bool LaunchTmaStage(
        const void *aCodes, const void *aScales,
        const void *bCodes, const void *bScales,
        const uint8_t *const *packedExperts, RecordLayout records, RouteGroups g, const float *gGlob, const float *uGlob,
        const float *rowSc, const float *scores,
        uint8_t *prodCodes, uint8_t *prodScales, float *outF32,
        int aRows, int experts, int sms, float limit, cudaStream_t stream,
        float *partials = nullptr, int tokens = 0, const void *shared = nullptr, const half *gate = nullptr) {
    constexpr auto sw = (C::step_k == 128) ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
    constexpr auto l2 = C::gate ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE;
    TmaMaps maps{};
    if (!MakeTensorMap(maps.aCodes, aCodes, C::k / 2, aRows, C::code_bytes, C::cols, sw) ||
        !MakeTensorMap(maps.aScales, aScales, C::a_scale_stride, aRows, 16, C::cols, CU_TENSOR_MAP_SWIZZLE_NONE)) {
        return false;
    }
    if constexpr (C::records) {
        constexpr int rows = C::rows * C::branches;
        if (!MakeTensorMap(maps.bCodes, bCodes, C::k / 2, rows, C::code_bytes, C::feats, sw, l2, records) ||
            !MakeTensorMap(maps.bScales, bScales, C::k / 16, rows, 16, C::feats, CU_TENSOR_MAP_SWIZZLE_NONE, l2, records))
            return false;
    } else if constexpr (!Packed) {
        const uint64_t rows = uint64_t(experts) * C::rows * C::branches;
        if (!MakeTensorMap(maps.bCodes, bCodes, C::k / 2, rows, C::code_bytes, C::feats, sw, l2) ||
            !MakeTensorMap(maps.bScales, bScales, 16, (rows / 128) * (C::k / 64) * 32,
                       16, C::scale_box_rows, CU_TENSOR_MAP_SWIZZLE_NONE, l2)) return false;
    }
    const int smem = KernelSmemBytes<C>();
    const int grid = sms * C::blocks_per_sm;
    constexpr int width = C::gate || C::atomicDown ? C::rows : C::downStripWidth;
    if constexpr (C::atomicDown) {
        static_assert(C::cols == GateC128::cols, "Atomic down reuses the gate/up job list");
        // When shared expert already preinitialized outF32 in-place (shared == outF32 && !gate),
        // WriteExpertOutput is an exact no-op self-copy; skipping it also enables direct Gate->Down PDL.
        if (shared != static_cast<const void *>(outF32) || gate != nullptr) {
            WriteExpertOutput<C><<<(tokens * (width / 4) + 255) / 256, 256, 0, stream>>>(
                nullptr, reinterpret_cast<float4 *>(outF32), 0, tokens, shared, gate);
        }
    }
    for (int first = 0; first < C::rows; first += width) {
        LaunchMoePdl(TmaNvfp4MoeKernel<C, Packed>, dim3(grid), dim3(C::threads), size_t(smem), stream, true,
            maps, packedExperts, g, gGlob, uGlob, rowSc, scores, prodCodes, prodScales, (C::gate || C::atomicDown) ? outF32 : partials, limit, first, tokens, records);
        if constexpr (!C::gate && !C::atomicDown) {
            WriteExpertOutput<C><<<(tokens * (width / 4) + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const float4 *>(partials), reinterpret_cast<float4 *>(outF32), first, tokens, shared, gate);
        }
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

struct WorkspaceView {
    int maxRoutes = 0;
    RouteGroups groups{};
    int *hist = nullptr;
    float *rowScale = nullptr;
    uint8_t *inCodes = nullptr;
    uint8_t *inScales = nullptr;
    uint8_t *prodCodes = nullptr;
    uint8_t *prodScales = nullptr;
    cudaStream_t routeStream = nullptr;
    cudaEvent_t routesReady = nullptr;
    cudaEvent_t routesDone = nullptr;

    // A null base computes the allocation size. Align each tensor-map base
    // independently, including when the number of routes is not a tile multiple.
    size_t Layout(void *base, int routes) {
        size_t offset = 0;
        auto take = [&](auto *&ptr, size_t count) {
            offset = (offset + 127) & ~size_t(127);
            if (base) ptr = reinterpret_cast<std::decay_t<decltype(ptr)>>(static_cast<uint8_t *>(base) + offset);
            offset += count * sizeof(*ptr);
        };
        take(hist, kHistBlocks * kMaxExperts);
        take(groups.counts, kMaxExperts);
        take(groups.offsets, kMaxExperts + 1);
        take(groups.assignments, routes);
        take(groups.packedOf, routes);
        take(groups.jobExperts, routes / 16 + kMaxExperts);
        take(groups.jobCols, routes / 16 + kMaxExperts);
        take(groups.numJobs, 1);
        take(groups.workCursor, 1);
        take(rowScale, routes);
        take(inCodes, size_t(routes) * (2048 / 2));
        take(inScales, size_t(routes) * (2048 / 16));
        take(prodCodes, size_t(routes) * (512 / 2));
        take(prodScales, size_t(routes) * (512 / 16));
        if (base) maxRoutes = routes;
        return offset;
    }
};

struct DeviceWorkspace : WorkspaceView {
    std::mutex submit;
    cudaEvent_t lastUse = nullptr;
    void *storage = nullptr;

    void Release() {
        if (storage) { cudaFree(storage); storage = nullptr; }
        if (lastUse) { cudaEventDestroy(lastUse); lastUse = nullptr; }
        if (routesDone) { cudaEventDestroy(routesDone); routesDone = nullptr; }
        if (routesReady) { cudaEventDestroy(routesReady); routesReady = nullptr; }
        if (routeStream) { cudaStreamDestroy(routeStream); routeStream = nullptr; }
        maxRoutes = 0;
    }

    ~DeviceWorkspace() { Release(); }

    bool Ensure(int routes) {
        if (routes <= maxRoutes) return true;
        Release();
        const bool ok = cudaEventCreateWithFlags(&lastUse, cudaEventDisableTiming) == cudaSuccess &&
            cudaMalloc(&storage, Layout(nullptr, routes)) == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
            Release();
            return false;
        }
        cudaStreamCreateWithFlags(&routeStream, cudaStreamNonBlocking);
        cudaEventCreateWithFlags(&routesReady, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&routesDone, cudaEventDisableTiming);
        Layout(storage, routes);
        return true;
    }
};

static std::mutex gWorkspaceMutex;
static std::map<int, DeviceWorkspace> gWorkspaces;

} // namespace

template <typename Kernel>
static bool PrepareTmaKernel(Kernel fn, int smem) {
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
}

// An optional specialization must never disable the ordered fallback.
template<bool Packed, class Down = DownAtomic>
static bool AtomicDownSupported(int device) {
    static thread_local int lastDevice = -1;
    static thread_local bool ready = false;
    if (lastDevice != device) {
        ready = PrepareTmaKernel(TmaNvfp4MoeKernel<Down, Packed>, KernelSmemBytes<Down>());
        lastDevice = device;
    }
    return ready;
}

template<bool Packed, bool Records = false>
static bool CheckKernels(int device) {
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
    if constexpr (Records) {
        using Gate = RecordStage<GateC128>;
        using Down = RecordStage<DownC128>;
        ok = ok && PrepareTmaKernel(TmaNvfp4MoeKernel<Gate>, KernelSmemBytes<Gate>()) &&
             PrepareTmaKernel(TmaNvfp4MoeKernel<Down>, KernelSmemBytes<Down>());
    } else if (ok) {
        ok = PrepareTmaKernel(TmaNvfp4MoeKernel<GateC128, Packed>, KernelSmemBytes<GateC128>()) &&
             PrepareTmaKernel(TmaNvfp4MoeKernel<DownC128, Packed>, KernelSmemBytes<DownC128>()) &&
             PrepareTmaKernel(TmaNvfp4MoeKernel<GateC64, Packed>,  KernelSmemBytes<GateC64>()) &&
             PrepareTmaKernel(TmaNvfp4MoeKernel<DownC64, Packed>,  KernelSmemBytes<DownC64>()) &&
             PrepareTmaKernel(TmaNvfp4MoeKernel<GateC32, Packed>,  KernelSmemBytes<GateC32>()) &&
             PrepareTmaKernel(TmaNvfp4MoeKernel<DownC32, Packed>,  KernelSmemBytes<DownC32>());
    }
    cache[device] = ok;
    return ok;
}

// Each routed weight pair is streamed once per tile. Prefer keeping the
// activation rows and block scales in L1 across adjacent output tiles.
__device__ __forceinline__ uint2 LoadRoutedWeight(const uint2 *p) {
    uint2 value;
    asm("ld.global.L1::evict_first.L2::64B.v2.u32 {%0,%1}, [%2];"
        : "=r"(value.x), "=r"(value.y) : "l"(p));
    return value;
}

// The native TMA pack is row-major E2M1 plus tiled UE4M3 scales. The
// same FP16 MMA used by compact Linear can consume it without repacking.
template<bool Gate, bool FloatInput, bool Grouped, int KWarps, bool Records>
__global__ void RoutedW4A16Kernel(const uint8_t *codes, const uint8_t *scales,
        const float *global, const float *upGlobal, const void *input, const int *ids,
        const float *scores, void *output, int experts, int width, int columns,
        int topk, float limit, bool fusedGate, bool direct, const int *plan, int routes, RecordLayout records) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int part = lane % 4, fragment = lane / 4;
    const int tile = blockIdx.x;
    const int first = tile / RouteChunk * RouteChunk;
    const int count = min(RouteChunk, routes - first);
    const int *slots = nullptr;
    int route = tile, expert;
    if constexpr (Grouped) {
        const int *chunk = plan + size_t(tile / RouteChunk) * RouteChunkStride;
        const int offset = tile % RouteChunk;
        if (offset * 8 >= chunk[9 * count]) return;
        slots = chunk + offset * 8;
        route = first + min(slots[fragment], count - 1);
        expert = chunk[8 * count + offset];
    } else {
        expert = ids[tile];
    }
    const int colBase = blockIdx.y * (Gate ? 8 : 16);
    const int col = colBase + fragment;
    const int paired = col + (Gate ? columns / 2 : 8);
    const int row = Gate ? route / topk : route;
    const int groups = width / 16;
    float acc[4] = {};
    const bool valid = unsigned(expert) < unsigned(experts);
    const size_t offsetBytes = Records && valid ? size_t(records.slots[expert * records.keyStride]) * records.stride : 0;
    if (valid) {
        const size_t base = Records ? 0 : size_t(expert) * columns * groups;
        const auto *w = reinterpret_cast<const uint2 *>(codes + offsetBytes) + base;
        const auto *s = scales + offsetBytes + base;
        for (int tile = warp; tile < width / 64; tile += KWarps) {
            const int group = 4 * tile + part;
            const uint2 *aPtr = w + size_t(col) * groups + group;
            const uint2 *bPtr = w + size_t(paired) * groups + group;
            const uint2 a = Grouped ? LoadRoutedWeight(aPtr) : *aPtr;
            const uint2 b = Grouped ? LoadRoutedWeight(bPtr) : *bPtr;
            auto blockScale = [&](int feature) {
                int i = Records ? feature * groups + group :
                    fastllm_native_layout::ScaleIndex(feature, group, groups);
                return fastllm_compact_gemv::BlockScale(s[i]);
            };
            const half2 sa = blockScale(col), sb = blockScale(paired);
            const size_t offset = size_t(row) * width + group * 16;
            uint4 x[2];
            if constexpr (FloatInput) {
                const auto *v = reinterpret_cast<const float4 *>(static_cast<const float *>(input) + offset);
                half2 pairs[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 f = v[i];
                    pairs[2 * i] = direct ? __floats2half2_rn(f.x, f.y) : __halves2half2(__float2half_rz(f.x), __float2half_rz(f.y));
                    pairs[2 * i + 1] = direct ? __floats2half2_rn(f.z, f.w) : __halves2half2(__float2half_rz(f.z), __float2half_rz(f.w));
                }
                memcpy(x, pairs, sizeof(x));
            } else {
                const auto *v = reinterpret_cast<const uint4 *>(static_cast<const half *>(input) + offset);
                x[0] = v[0]; x[1] = v[1];
            }
            fastllm_compact_gemv::DotWeightRows(acc, fastllm_fp4::ExpandWord(a.x, sa), fastllm_fp4::ExpandWord(b.x, sb), x[0]);
            fastllm_compact_gemv::DotWeightRows(acc, fastllm_fp4::ExpandWord(a.y, sa), fastllm_fp4::ExpandWord(b.y, sb), x[1]);
        }
    }
    __shared__ float4 partial[KWarps][Grouped ? 32 : 8];
    if (Grouped || part == 0)
        partial[warp][Grouped ? lane : fragment] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncthreads();
    if (warp || (!Grouped && part != 0)) return;
    float4 sum = {};
#pragma unroll
    for (int i = 0; i < KWarps; ++i) {
        const float4 v = partial[i][Grouped ? lane : fragment];
        sum.x += v.x; sum.z += v.z;
        if constexpr (Grouped) { sum.y += v.y; sum.w += v.w; }
    }
    const size_t globalIndex = Records ? offsetBytes / sizeof(float) : size_t(expert);
    const float scale = valid ? global[globalIndex] : 0.f;
#pragma unroll
    for (int j = 0; j < (Grouped ? 2 : 1); ++j) {
        int target = tile;
        if constexpr (Grouped) {
            if (slots[2 * part + j] >= count) continue;
            target = first + slots[2 * part + j];
        }
        float a = j ? sum.y : sum.x, b = j ? sum.w : sum.z;
        if constexpr (Gate) {
            const half g = __float2half_rn(a * scale);
            const half u = __float2half_rn(b * (valid ? upGlobal[globalIndex] : 0.f));
            if (fusedGate) {
                float gate = __half2float(g), up = __half2float(u);
                if (limit > 0.f) { gate = fminf(gate, limit); up = fminf(fmaxf(up, -limit), limit); }
                static_cast<half *>(output)[size_t(target) * (columns / 2) + col] =
                    __float2half_rn(gate / (1.f + expf(-gate)) * up);
            } else {
                half *dest = static_cast<half *>(output) + size_t(target) * columns;
                dest[col] = g; dest[paired] = u;
            }
        } else {
            const float factor = scale * (scores && valid ? scores[target] : 1.f);
            float *dest = static_cast<float *>(output) + size_t(target) * columns;
            dest[col] = direct ? a * factor : __half2float(__float2half_rn(a * factor));
            dest[paired] = direct ? b * factor : __half2float(__float2half_rn(b * factor));
        }
    }
}

template<class Launch>
static void DispatchW4A16(const WeightsView &w, const int *plan, Launch launch) {
    auto dispatch = [&](auto grouped) {
        if (w.records.slots) launch(grouped, std::true_type{});
        else launch(grouped, std::false_type{});
    };
    if (plan) dispatch(std::true_type{});
    else dispatch(std::false_type{});
}

void GateW4A16(const WeightsView &w, const void *input, bool floatInput, bool direct, const int *ids,
               int routes, int topk, float limit, void *output, bool fused, const int *plan, void *stream) {
    auto launch = [&](auto floatTag, auto groupedTag, auto recordTag) {
        constexpr bool fp32 = decltype(floatTag)::value, grouped = decltype(groupedTag)::value;
        constexpr int kw = grouped ? 8 : 4;
        RoutedW4A16Kernel<true, fp32, grouped, kw, decltype(recordTag)::value><<<dim3(routes, w.intermediate / 8), kw * 32,
            0, static_cast<cudaStream_t>(stream)>>>(w.gateUpCodes, w.gateUpScales, w.gateGlobal,
            w.upGlobal, input, ids, nullptr, output, w.experts, w.hidden, 2 * w.intermediate,
            topk, limit, fused, direct, plan, routes, w.records);
    };
    DispatchW4A16(w, plan, [&](auto grouped, auto records) {
        if (floatInput) launch(std::true_type{}, grouped, records);
        else launch(std::false_type{}, grouped, records);
    });
}

void DownW4A16(const WeightsView &w, const void *input, const int *ids, const float *scores, int routes,
               float *output, bool direct, const int *plan, void *stream) {
    DispatchW4A16(w, plan, [&](auto groupedTag, auto recordTag) {
        constexpr bool grouped = decltype(groupedTag)::value;
        constexpr int kw = 4;
        RoutedW4A16Kernel<false, false, grouped, kw, decltype(recordTag)::value><<<dim3(routes, w.hidden / 16), kw * 32,
            0, static_cast<cudaStream_t>(stream)>>>(w.downCodes, w.downScales, w.downGlobal, nullptr, input, ids, scores,
            output, w.experts, w.intermediate, w.hidden, 1, 0.f, false, direct, plan, routes, w.records);
    });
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

template<bool Packed = false>
static bool EnqueuePrefill(const PrefillParams &p, WorkspaceView &ws,
                           const uint8_t *const *gateTable = nullptr, const uint8_t *const *downTable = nullptr) {
    const auto &w = p.weights;
    bool joined = false;
    const RouteGroups &g = ws.groups;
    for (int sliceStart = 0; sliceStart < p.batch; sliceStart += kMaxSliceBatch) {
        const int sliceBatch = std::min(kMaxSliceBatch, p.batch - sliceStart);
        const int sliceRoutes = sliceBatch * p.topk;
        const int avgRoutes = sliceRoutes / w.experts;
        // Record stages require K=256 and share the 128-column job list.
        const int cols = (w.records.slots || avgRoutes >= 100) ? 128 : (avgRoutes >= 40 ? 64 : 32);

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

        cudaStream_t mainStream = static_cast<cudaStream_t>(p.stream);
        const bool streamOut = sliceBatch >= kStreamedInputMinRows;
        const bool overlapRoutes = streamOut &&
            ws.routeStream && ws.routesReady && ws.routesDone;
        cudaStream_t rStream = overlapRoutes ? ws.routeStream : mainStream;
        if (overlapRoutes) {
            cudaEventRecord(ws.routesReady, mainStream);
            cudaStreamWaitEvent(rStream, ws.routesReady, 0);
        }

        CountRoutesHistKernel<<<kHistBlocks, kMaxExperts, 0, rStream>>>(
            sliceIdx, ws.hist, sliceRoutes, w.experts);
        LaunchMoePdl(ScanRoutesJobsKernel, dim3(1), dim3(kMaxExperts), 0, rStream, true,
            ws.hist, g, w.experts, cols);
        LaunchMoePdl(PackRoutesKernel, dim3(kHistBlocks), dim3(32), 0, rStream, true,
            sliceIdx, ws.hist, g, sliceRoutes, w.experts);
        if (overlapRoutes) {
            cudaEventRecord(ws.routesDone, rStream);
        }

        if (!joined && p.beforeOutputWrite) {
            joined = true;
            p.beforeOutputWrite();
        }

        // Gate/up only writes its product after this gather. Borrow that storage
        // for the token-major input; each token has room for 8 x 512 FP4 values.
        uint8_t *codes = streamOut ? ws.prodCodes : ws.inCodes;
        uint8_t *scales = streamOut ? ws.prodScales : ws.inScales;
        float *rowScale = streamOut ? reinterpret_cast<float *>(codes + size_t(sliceBatch) * (w.hidden / 2)) : ws.rowScale;
        if (p.floatInput) {
            if (streamOut) {
                PrepareA4InputKernel<2048, 8, true, true, Packed><<<sliceBatch, 128, 0, mainStream>>>(
                    sliceIn, g.packedOf,
                    codes, scales, rowScale, sliceBatch);
            } else {
                PrepareA4InputKernel<2048, 8, true, false, Packed><<<sliceBatch, 128, 0, mainStream>>>(
                    sliceIn, g.packedOf,
                    ws.inCodes, ws.inScales, ws.rowScale, sliceBatch);
            }
        } else {
            if (streamOut) {
                PrepareA4InputKernel<2048, 8, false, true, Packed><<<sliceBatch, 128, 0, mainStream>>>(
                    sliceIn, g.packedOf,
                    codes, scales, rowScale, sliceBatch);
            } else {
                PrepareA4InputKernel<2048, 8, false, false, Packed><<<sliceBatch, 128, 0, mainStream>>>(
                    sliceIn, g.packedOf,
                    ws.inCodes, ws.inScales, ws.rowScale, sliceBatch);
            }
        }
        if (overlapRoutes) {
            cudaStreamWaitEvent(mainStream, ws.routesDone, 0);
        }
        if (streamOut) {
            GatherA4ExpertRows<2048, 8><<<(sliceRoutes + 7) / 8, 256, 0, mainStream>>>(
                reinterpret_cast<const uint4 *>(codes), reinterpret_cast<const uint32_t *>(scales), rowScale,
                g.assignments, reinterpret_cast<uint4 *>(ws.inCodes), reinterpret_cast<uint32_t *>(ws.inScales),
                ws.rowScale, sliceRoutes);
        }
        if (cudaPeekAtLastError() != cudaSuccess) return false;

        const auto launch = [&](auto gate, auto down) {
            return gate(ws.inCodes, ws.inScales, w.gateUpCodes, w.gateUpScales,
                        gateTable, w.records, g, w.gateGlobal, w.upGlobal, ws.rowScale, sliceScores,
                        ws.prodCodes, ws.prodScales, sliceOut,
                        ws.maxRoutes, w.experts, p.sms, p.swigluLimit, mainStream, nullptr, 0, nullptr, nullptr) &&
                   down(ws.prodCodes, ws.prodScales, w.downCodes, w.downScales,
                        downTable, w.records, g, w.downGlobal, nullptr, nullptr, sliceScores,
                        nullptr, nullptr, sliceOut, ws.maxRoutes, w.experts, p.sms, 0.0f, mainStream,
                        reinterpret_cast<float *>(ws.inCodes), sliceBatch, sliceShared, sliceGate);
        };
        bool ok;
        if (w.records.slots) {
            const bool atomic = GetPrefillMode() == Nvfp4PrefillMode::Fast &&
                AtomicDownSupported<false, RecordStage<DownAtomic>>(p.device);
            ok = launch(LaunchTmaStage<RecordStage<GateC128>>,
                        atomic ? LaunchTmaStage<RecordStage<DownAtomic>> : LaunchTmaStage<RecordStage<DownC128>>);
        } else if (cols == 128) {
            const bool atomic = GetPrefillMode() == Nvfp4PrefillMode::Fast && AtomicDownSupported<Packed>(p.device);
            ok = launch(LaunchTmaStage<GateC128, Packed>,
                        atomic ? LaunchTmaStage<DownAtomic, Packed> : LaunchTmaStage<DownC128, Packed>);
        } else if (cols == 64) {
            ok = launch(LaunchTmaStage<GateC64, Packed>, LaunchTmaStage<DownC64, Packed>);
        } else {
            ok = launch(LaunchTmaStage<GateC32, Packed>, LaunchTmaStage<DownC32, Packed>);
        }
        if (!ok) return false;
    }
    return true;
}

bool ExecutePackedPrefill(const PrefillParams &p, const uint8_t *const *gate, const uint8_t *const *down,
                          Data &workspace) {
    if (!gate || !down || !p.input || !p.output || !p.indices || !p.scores || p.sms <= 0 ||
        p.batch < MinW4A4Rows || p.topk != 8 || p.weights.hidden != 2048 || p.weights.intermediate != 512 ||
        p.weights.experts < p.topk || p.weights.experts > kMaxExperts || !CheckKernels<true>(p.device)) return false;
    WorkspaceView ws;
    const int routes = std::min(p.batch, kMaxSliceBatch) * p.topk;
    const size_t bytes = ws.Layout(nullptr, routes);
    if (workspace.expansionSize && (workspace.dataType != INT8 || !workspace.cudaData ||
        workspace.dataDeviceIds.size() != 1 || workspace.dataDeviceIds[0] != p.device)) workspace.FreeSpace();
    workspace.dataDevice = CUDA;
    workspace.dataDeviceIds = {p.device};
    workspace.dataType = INT8;
    workspace.Resize({int(bytes)});
    workspace.Allocate(false);
    if (!workspace.cudaData) return false;
    ws.Layout(workspace.cudaData, routes);
    return EnqueuePrefill<true>(p, ws, gate, down);
}

bool Supported(int device) { return CheckKernels<false>(device); }

bool SupportsResident(int device, int hidden, int inter, int experts) {
    return hidden == GateC128::hidden && inter == GateC128::inter &&
           experts >= GateC128::topk && experts <= kMaxExperts && CheckKernels<false, true>(device);
}

bool ExecutePrefill(const PrefillParams &p) {
    const auto &w = p.weights;
    if (!(w.records.slots ? CheckKernels<false, true>(p.device) : Supported(p.device)) ||
        !w.gateUpCodes || !w.gateUpScales || !w.gateGlobal ||
        !w.upGlobal || !w.downCodes || !w.downScales || !w.downGlobal ||
        !p.input || !p.indices || !p.scores || !p.output ||
        w.hidden != 2048 || w.intermediate != 512 || p.topk != 8 ||
        w.experts <= 0 || w.experts > kMaxExperts || p.batch <= 0 || p.sms <= 0 ||
        (reinterpret_cast<uintptr_t>(p.output) & 15u) != 0u ||
        (p.shared && (reinterpret_cast<uintptr_t>(p.shared) & 15u) != 0u)) {
        return false;
    }

    cudaStream_t stream = static_cast<cudaStream_t>(p.stream);
    cudaStreamCaptureStatus capture;
    if (cudaStreamIsCapturing(stream, &capture) != cudaSuccess || capture == cudaStreamCaptureStatusInvalidated) return false;
    if (capture == cudaStreamCaptureStatusActive &&
        (stream != cudaStreamPerThread || !FastllmCudaGraphPoolTracksCurrentCapture())) return false;
    const int routes = std::min(p.batch, kMaxSliceBatch) * p.topk;
    if (p.batch < kStreamedInputMinRows || FastllmCudaGraphMemoryPoolActive() || FastllmCudaGraphPreparationActive()) {
        // Record the same allocation during warm-up that capture will pin.
        WorkspaceView ws;
        void *storage = nullptr;
        if (FastllmCudaTryMalloc(&storage, ws.Layout(nullptr, routes)) != FASTLLM_CUDA_TRY_MALLOC_SUCCESS) return false;
        auto release = [stream, capture](void *ptr) {
            if (capture == cudaStreamCaptureStatusActive) {
                FastllmCudaFree(ptr); // The graph pool retains the allocation for replay.
            } else if (!FastllmCudaFreeAfterStream(ptr, stream)) {
                checkCudaErrors("W4A4 workspace release", cudaStreamSynchronize(stream));
                FastllmCudaFree(ptr);
            }
        };
        std::unique_ptr<void, decltype(release)> scratch(storage, release);
        ws.Layout(storage, routes);
        return EnqueuePrefill(p, ws);
    }
    DeviceWorkspace *ws;
    {
        std::lock_guard<std::mutex> guard(gWorkspaceMutex);
        ws = &gWorkspaces[p.device];
    }
    std::lock_guard<std::mutex> submit(ws->submit);
    if (!ws->Ensure(routes)) return false;
    if (cudaStreamWaitEvent(stream, ws->lastUse, 0) != cudaSuccess) return false;
    const bool ok = EnqueuePrefill(p, *ws);
    if (cudaEventRecord(ws->lastUse, stream) != cudaSuccess) {
        cudaStreamSynchronize(stream);
        return false;
    }
    return ok;
}

} // namespace fastllm::cuda::nvfp4_tma_moe
