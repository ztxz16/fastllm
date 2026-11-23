// Native adapter for FlashInfer v0.7.4 SM90 MXFP4 MegaMoE (Apache-2.0).
// See third_party/flashinfer_mxfp4. No Torch, TVM-FFI or Python runtime.
#include "devices/cuda/fastllm-mxfp4-ep.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#define FI_MEGAMOE_NVLINK_BARRIER_TRAP_ONLY_TIMEOUT 1
#include <flashinfer/megamoe/sm90_mxfp4_mega_moe_fused.cuh>
#include <deep_gemm/impls/sm90_mega_moe_pre_dispatch.cuh>
#include "fastllm-cuda-router-topk.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// NVCC emits this spelling in host stubs for floating-point template arguments.
static constexpr float inf = __builtin_inff();
namespace {
namespace fm = flashinfer::megamoe;
constexpr int H = 4096, DECODE_CAP = 128, MAIN_PREFILL_CAP = 2048;
constexpr int EP_CTAS = 78;  // EP4/EP8 cross-rank scheduler specialization.
constexpr int SMEM = 232448;
thread_local std::string error;
void check(cudaError_t s) {
    if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
struct Allocation {
    void *p = nullptr;
    ~Allocation() { if (p) cudaFree(p); }
    void allocate(size_t bytes) { check(cudaMalloc(&p, bytes)); }
};
void descriptor(cute::TmaDescriptor &d, void *p, int width, int height,
        int boxWidth, int boxHeight, bool fp32 = false, bool swizzle = false) {
    cuuint64_t dims[] = {(uint64_t)width, (uint64_t)height};
    cuuint64_t strides[] = {(uint64_t)width * (fp32 ? 4 : 1)};
    cuuint32_t box[] = {(uint32_t)boxWidth, (uint32_t)boxHeight}, step[] = {1, 1};
    CUresult s = cuTensorMapEncodeTiled(reinterpret_cast<CUtensorMap *>(&d),
        fp32 ? CU_TENSOR_MAP_DATA_TYPE_FLOAT32 : CU_TENSOR_MAP_DATA_TYPE_UINT8,
        2, p, dims, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (s != CUDA_SUCCESS) throw std::runtime_error("MXFP4 EP TMA descriptor: " + std::to_string(s));
}

// Convert canonical adjacent E2M1 nibbles directly to the upstream braided,
// chunk-major tiles. The power-of-two scale shift is exactly compensated by
// an expert-global multiplier, applied BEFORE SwiGLU in the upstream kernel.
__global__ void pack(const uint8_t *src, uint8_t *dst, int n, int k, int shift, bool gateup) {
    constexpr int tileBytes = 128 * 68;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t size = (size_t)n * k / 2 + (size_t)n * k / 32;
    if (i >= size) return;
    size_t tile = i / tileBytes;
    int byte = i % tileBytes, kb = tile % (k / 128), nr = tile / (k / 128) * 128;
    if (byte < 8192) {
        int row = nr + (byte / 16) % 128;
        int col = kb * 128 + (byte / 2048) * 32 + (byte % 16) * 2;
        if (gateup) row = row / 16 * 8 + row % 8 + (row % 16 >= 8 ? n / 2 : 0);
        const uint8_t *w = src + (size_t)row * k / 2;
        int group = col / 8 * 8, pair = col % 8 / 2;
        constexpr int signSource[8] = {4, 0, 5, 1, 6, 2, 7, 3};
        unsigned a = w[col / 2] & 0x77;
        int s0 = group + signSource[2 * pair], s1 = group + signSource[2 * pair + 1];
        a |= ((w[s0 / 2] >> (s0 % 2 * 4)) & 8);
        a |= ((w[s1 / 2] >> (s1 % 2 * 4)) & 8) << 4;
        dst[i] = a;
    } else {
        int row = nr + (byte - 8192) / 4, col = kb * 4 + (byte - 8192) % 4;
        if (gateup) row = row / 16 * 8 + row % 8 + (row % 16 >= 8 ? n / 2 : 0);
        int value = src[(size_t)n * k / 2 + (size_t)row * (k / 32) + col];
        dst[i] = value + shift;
    }
}

// Recentring must represent every UE8M0 scale and the reciprocal global scale exactly.
bool expertScaleShift(const uint8_t *source, int n, int k, int &shift) {
    std::vector<uint8_t> scales(static_cast<size_t>(n) * k / 32);
    check(cudaMemcpy(scales.data(), source + static_cast<size_t>(n) * k / 2,
                     scales.size(), cudaMemcpyDeviceToHost));
    const auto bounds = std::minmax_element(scales.begin(), scales.end());
    const int lo = *bounds.first, hi = *bounds.second;
    shift = 122 - lo;
    const float global = std::ldexp(1.0f, -shift);
    if (lo && hi != 255 && hi - lo <= 11 && std::isfinite(global) && global != 0) return true;
    error = "scales [" + std::to_string(lo) + "," + std::to_string(hi) + "] exceed the lossless FP8 range";
    return false;
}

struct Base {
    int device;
    virtual ~Base() = default;
    virtual void forward(const void *, void *, const int32_t *, const float *, int, int, const int *) = 0;
};
struct SelectLocalRoutes {
    const float *bias;
    uint8_t *slots = nullptr;
    float *expertWeights = nullptr;
    template<uint32_t Stride>
    __device__ void write(uint32_t row, uint32_t k, const int32_t *, const float *probabilities,
                          int64_t *outIds, float *, float scale) const {
        // Each source CTA initializes only its own token column.
        if (threadIdx.x < 256) {
            slots[threadIdx.x * 8 + row] = 0;
            expertWeights[threadIdx.x * 8 + row] = 0.f;
        }
        __syncthreads();
        if (threadIdx.x >= 32) return;
        __shared__ fastllm::cuda::RouterTopKScratch<8> scratch;
        __shared__ int32_t ids[8];
        __shared__ float weights[8];
        fastllm::cuda::SelectRouterTopK<256,8>(probabilities + row * 256, bias, ids, weights,
                                              true, true, scale, scratch);
        __syncwarp();
        if (threadIdx.x < 8) {
            const uint32_t slot = row * k + threadIdx.x;
            outIds[slot] = ids[threadIdx.x];
            slots[ids[threadIdx.x] * 8 + row] = threadIdx.x + 1;
            expertWeights[ids[threadIdx.x] * 8 + row] = weights[threadIdx.x];
        }
    }
};

template<int R, int E = 256, int K = 8, int I = 2048> struct Mega {
    static constexpr int LE = E / R;
    static constexpr int PREFILL_CAP = E == 128 ? 256 : MAIN_PREFILL_CAP;
    static constexpr int DecodeBlock = R == 8 ? 32 : 24;
    static constexpr int DecodeStages = R == 4 ? 4 : 3;
    using Buffers = fm::layout::MegaMoEBuffers;
    template<int CAP> struct Plan {
        static constexpr int POOL = R == 1 ? kFastllmMxfp4LocalMaxRows * K * 8 : fm::layout::get_num_max_pool_tokens(R, CAP, K, LE);
        // Decode includes 8-row tiles; prefill only uses 24/64 (EP4)
        // or 64 (EP8). Each tile owns 128 scaling-factor rows.
        static constexpr int MIN_BM = CAP == DECODE_CAP ? 8 : (R == 4 ? 24 : 64);
        static constexpr int SFPOOL = POOL / MIN_BM * 128;
        static Buffers buffers(void *p) { return Buffers(p, R, E, CAP, K, H, I, POOL, SFPOOL); }
        static size_t outputOffset() {
            auto b = buffers(nullptr);
            return ((size_t)b.combine_token_buffer.get_end_ptr() + 255) & ~size_t(255);
        }
        static size_t bytes() { return outputOffset() + CAP * H * sizeof(uint16_t); }
        template<int BM, int STAGES, bool SWAP, bool RS, int LocalRows = (R == 1 ? 1 : 0), bool Grouped = false> static auto kernel() {
            constexpr int EPW = R == 1 ? LE : BM == 8 ? 16 : LE;
            return &fm::sm90_mxfp4_mega_moe_fused_impl<EP_CTAS, R, H, I, E, K, CAP,
                EPW, BM, 256, POOL, SFPOOL, STAGES,
                cute::numeric_limits<float>::infinity(), true, SWAP, SWAP, true, R != 1, RS, false, LocalRows, Grouped>;
        }
    };
    using Decode = Plan<DECODE_CAP>;
    using Prefill = Plan<PREFILL_CAP>;
    // Independent control counters and data arenas let large eager calls and
    // captured decode calls alternate without allocation or counter resets.
    static size_t bytes() { return Decode::bytes() + (R == 1 ? 0 : Prefill::bytes()); }
    static bool supportsDevice(const cudaDeviceProp &prop) {
        if (prop.major != 9 || prop.minor != 0 || prop.sharedMemPerBlockOptin < SMEM) return false;
        return R == 1 ? prop.multiProcessorCount > 0 : prop.multiProcessorCount == EP_CTAS;
    }
    // One persistent CTA per visible SM. Check each local variant before a model
    // commits to packed-only expert weights.
    static bool configureLocalKernels() {
        const auto resident = [](auto kernel) {
            int blocks = 0;
            constexpr int threads = fm::sm90_mxfp4_num_threads(true, true, 8);
            if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM) != cudaSuccess ||
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, SMEM) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            return blocks >= 1;
        };
        return resident(Decode::template kernel<8,8,true,true>()) &&
               resident(Decode::template kernel<8,8,true,true,kFastllmMxfp4LocalMaxRows>()) &&
               resident(Decode::template kernel<8,8,true,true,kFastllmMxfp4LocalMaxRows,true>());
    }
    struct Descriptors { cute::TmaDescriptor a1, s1, out, a2, s2; };
    struct Layer : Base {
        int rank, gridCtas;
        void *workspace;
        std::array<int64_t, R> peers;
        Allocation gate, down, globals;
        std::array<Descriptors, 3> decodeDescriptors, prefillDescriptors;
        Layer() { check(cudaGetDevice(&device)); }
        void forward(const void *input, void *output, const int32_t *ids, const float *scores,
                     int rows, int commonRows, const int *live) override {
            Mega::run(*this, input, output, ids, scores, rows, commonRows, live);
        }
    };
    template<int CAP> static void prepareDescriptors(Descriptors &d, Buffers &b, int bm) {
        constexpr int POOL = Plan<CAP>::POOL, SFPOOL = Plan<CAP>::SFPOOL;
        descriptor(d.a1, b.l1_token_buffer.base, H, POOL, 128, bm, false, true);
        descriptor(d.s1, b.l1_sf_buffer.base, SFPOOL, H / 128, bm, 1, true);
        descriptor(d.out, b.l2_token_buffer.base, I, POOL, 128, bm);
        descriptor(d.a2, b.l2_token_buffer.base, I, POOL, 128, bm, false, true);
        descriptor(d.s2, b.l2_sf_buffer.base, SFPOOL, I / 128, bm, 1, true);
    }
    static Layer *create(const void *const *gate, const void *const *down,
            void *workspace, size_t size, const void *const *peers, int rank, const int *shifts = nullptr) {
        if (!workspace || size < bytes() || rank < 0 || rank >= R || peers[rank] != workspace)
            throw std::runtime_error("Invalid MXFP4 EP workspace");
        auto l = std::make_unique<Layer>();
        cudaDeviceProp prop{}; check(cudaGetDeviceProperties(&prop, l->device));
        if (!supportsDevice(prop))
            throw std::runtime_error("Unsupported device for this SM90 MXFP4 MegaMoE grid");
        if constexpr (R == 1) {
            if (!configureLocalKernels())
                throw std::runtime_error("SM90 TP-local MXFP4 requires a fully resident grid");
        }
        l->gridCtas = R == 1 ? prop.multiProcessorCount : EP_CTAS;
        l->rank = rank; l->workspace = workspace;
        for (int r = 0; r < R; ++r) l->peers[r] = (int64_t)peers[r];
        const size_t gateBytes = (size_t)(2 * I) * H / 32 * 17;
        const size_t downBytes = (size_t)H * I / 32 * 17;
        l->gate.allocate(LE * gateBytes);
        l->down.allocate(LE * downBytes);
        l->globals.allocate(2 * LE * sizeof(float));
        std::vector<float> gs(2 * LE);
        for (int e = 0; e < LE; ++e) for (int leg = 0; leg < 2; ++leg) {
            const int n = leg ? H : 2 * I, k = leg ? I : H;
            const auto *src = (const uint8_t *)(leg ? down[e] : gate[e]);
            if (!src) throw std::runtime_error("Missing MXFP4 expert");
            int shift = 0;
            if (shifts) shift = shifts[leg * LE + e];
            else if (!expertScaleShift(src, n, k, shift))
                throw std::runtime_error("MXFP4 expert " + std::to_string(rank * LE + e) +
                    (leg ? " down: " : " gate/up: ") + error);
            gs[leg * LE + e] = std::ldexp(1.0f, -shift);
            size_t packedBytes = leg ? downBytes : gateBytes;
            auto *dst = (uint8_t *)(leg ? l->down.p : l->gate.p) + e * packedBytes;
            pack<<<(packedBytes + 255) / 256, 256, 0, cudaStreamPerThread>>>(src, dst, n, k, shift, !leg);
            check(cudaGetLastError());
        }
        check(cudaMemcpyAsync(l->globals.p, gs.data(), gs.size() * sizeof(float), cudaMemcpyHostToDevice, cudaStreamPerThread));
        check(cudaStreamSynchronize(cudaStreamPerThread));
        auto decode = Decode::buffers(workspace);
        prepareDescriptors<DECODE_CAP>(l->decodeDescriptors[0], decode, 8);
        if constexpr (R != 1) {
            check(cudaFuncSetAttribute(Decode::template kernel<8, 8, true, true>(), cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
            prepareDescriptors<DECODE_CAP>(l->decodeDescriptors[1], decode, DecodeBlock);
            prepareDescriptors<DECODE_CAP>(l->decodeDescriptors[2], decode, 64);
            auto prefill = Prefill::buffers((char *)workspace + Decode::bytes());
            if constexpr (R == 4)
                prepareDescriptors<PREFILL_CAP>(l->prefillDescriptors[1], prefill, 24);
            prepareDescriptors<PREFILL_CAP>(l->prefillDescriptors[2], prefill, 64);
            check(cudaFuncSetAttribute(Decode::template kernel<DecodeBlock, DecodeStages, true, false>(), cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
            check(cudaFuncSetAttribute(Decode::template kernel<64, 3, false, false>(), cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
            if constexpr (R == 4)
                check(cudaFuncSetAttribute(Prefill::template kernel<24, 3, true, false>(), cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
            check(cudaFuncSetAttribute(Prefill::template kernel<64, 3, false, false>(), cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        }
        return l.release();
    }
    template<int CAP, int BM, int STAGES, bool SWAP, bool RS, int LocalRows = (R == 1 ? 1 : 0), bool Grouped = false>
    static void launch(Layer &l, void *y, int rows, int di) {
        const size_t offset = CAP == DECODE_CAP ? 0 : Decode::bytes();
        const auto &d = (CAP == DECODE_CAP ? l.decodeDescriptors : l.prefillDescriptors)[di];
        auto peers = l.peers;
        for (auto &p : peers) p += offset;
        auto sym = fm::layout::SymBuffer<R>(peers, l.rank);
        Plan<CAP>::template kernel<BM, STAGES, SWAP, RS, LocalRows, Grouped>()<<<l.gridCtas, fm::sm90_mxfp4_num_threads(SWAP, RS, BM), SMEM, cudaStreamPerThread>>>(
            y, nullptr, rows, sym, d.a1, d.s1, d.out, d.a2, d.s2,
            (const uint8_t *)l.gate.p, (const uint8_t *)l.down.p,
            (const float *)l.globals.p, (const float *)l.globals.p + LE, nullptr);
    }
    template<int CAP, class Routes = fastllm_ep8_deep_gemm::CopySelectedRoutes> static void runPlan(Layer &l, const void *x, void *y,
            const int32_t *idx, const float *scores, int rows, int commonRows, const int *live, Routes routes = {}) {
        const size_t offset = CAP == DECODE_CAP ? 0 : Decode::bytes();
        auto b = Plan<CAP>::buffers((char *)l.workspace + offset);
        // Clear the entire selected arena's route table, including idle sources.
        constexpr int threads = H / 8;
        const int paddedRows = R == 1 ? rows : CAP;
        const int paddingBlocks = ((paddedRows - rows) * K + threads - 1) / threads;
        constexpr bool grouped = std::is_same_v<Routes,SelectLocalRoutes>;
        if constexpr (grouped) {
            // Local TP does not use the EP exchange arenas.
            routes.slots = static_cast<uint8_t *>(b.input_token_buffer.base);
            routes.expertWeights = static_cast<float *>(b.input_sf_buffer.base);
        }
        fastllm_ep8_deep_gemm::sm90_mega_moe_pre_dispatch_kernel<128, false, true,
            R == 1 ? Plan<CAP>::SFPOOL : 1, R == 1 && !grouped ? 8 : 1, Routes>
            <<<rows + paddingBlocks, threads, 0, cudaStreamPerThread>>>(
                static_cast<const __nv_bfloat16 *>(x), idx, scores,
                static_cast<__nv_fp8_e4m3 *>(R == 1 ? b.l1_token_buffer.base : b.input_token_buffer.base),
                static_cast<float *>(R == 1 ? b.l1_sf_buffer.base : b.input_sf_buffer.base),
                static_cast<int64_t *>(b.input_topk_idx_buffer.base),
                static_cast<float *>(R == 1 ? b.l1_topk_weights_buffer.base : b.input_topk_weights_buffer.base),
                rows, paddedRows, H, H / 128, K, 1.0f, live, routes);
        // The fused combine writes commonRows via 16-byte-aligned TMA stores.
        // Stage short or unaligned output views to preserve their bounds.
        void *dst = y;
        if (rows < commonRows || reinterpret_cast<uintptr_t>(y) % alignof(uint4) != 0)
            dst = static_cast<char *>(l.workspace) + offset + Plan<CAP>::outputOffset();
        const int routedRows = commonRows * R * K;
        if constexpr (R == 1) {
            if constexpr (grouped)
                launch<CAP, 8, 8, true, true, kFastllmMxfp4LocalMaxRows, true>(l, dst, rows, 0);
            else if (rows == 1) launch<CAP, 8, 8, true, true>(l, dst, rows, 0);
            else launch<CAP, 8, 8, true, true, kFastllmMxfp4LocalMaxRows>(l, dst, rows, 0);
        } else if constexpr (CAP == DECODE_CAP) {
            // The cutoff is 24 routed rows per expert for both EP4 and EP8.
            if (commonRows <= 16) launch<CAP, 8, 8, true, true>(l, dst, commonRows, 0);
            else if (routedRows <= 24 * E) launch<CAP, DecodeBlock, DecodeStages, true, false>(l, dst, commonRows, 1);
            else launch<CAP, 64, 3, false, false>(l, dst, commonRows, 2);
        } else if constexpr (R == 4) {
            if (routedRows <= 24 * E) launch<CAP, 24, 3, true, false>(l, dst, commonRows, 1);
            else launch<CAP, 64, 3, false, false>(l, dst, commonRows, 2);
        } else launch<CAP, 64, 3, false, false>(l, dst, commonRows, 2);
        check(cudaGetLastError());
        if (rows && dst != y) check(cudaMemcpyAsync(y, dst,
            (size_t)rows * H * 2, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    }
    static void run(Layer &l, const void *x, void *y, const int32_t *idx,
            const float *scores, int rows, int commonRows, const int *live) {
        if (rows < 0 || rows > commonRows || commonRows < 1 || commonRows > PREFILL_CAP || !x || !y || !idx || !scores)
            throw std::runtime_error("Invalid MXFP4 EP row count or pointer");
        int device; check(cudaGetDevice(&device));
        if (device != l.device) throw std::runtime_error("MXFP4 EP device mismatch");
        if constexpr (R == 1) {
            if (commonRows != rows || rows > kFastllmMxfp4LocalMaxRows)
                throw std::runtime_error("Invalid local TP MegaMoE row count");
            runPlan<DECODE_CAP>(l, x, y, idx, scores, rows, commonRows, live);
        } else if (commonRows <= DECODE_CAP) runPlan<DECODE_CAP>(l, x, y, idx, scores, rows, commonRows, live);
        else runPlan<PREFILL_CAP>(l, x, y, idx, scores, rows, commonRows, live);
    }
};
}

// Each TP rank runs an independent one-rank MegaMoE over its own 256-wide
// intermediate shard. The model reduces the eight partial hidden vectors.
using LocalTPMega = Mega<1, 256, 8, 256>;
extern "C" size_t fastllm_mxfp4_tp8_workspace_bytes(int device) {
    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, device));
    if (!LocalTPMega::supportsDevice(prop)) return 0;
    int owner;
    check(cudaGetDevice(&owner));
    if (owner != device) check(cudaSetDevice(device));
    const bool resident = LocalTPMega::configureLocalKernels();
    if (owner != device) check(cudaSetDevice(owner));
    return resident ? LocalTPMega::bytes() : 0;
}
extern "C" int fastllm_mxfp4_tp8_validate(const void *const *gate, const void *const *down, int *shifts) {
    try {
        for (int e = 0; e < 256; ++e) {
            if (!expertScaleShift(static_cast<const uint8_t *>(gate[e]), 512, H, shifts[e]) ||
                !expertScaleShift(static_cast<const uint8_t *>(down[e]), H, 256, shifts[256 + e])) return 0;
        }
        return 1;
    } catch (const std::exception &e) { error = e.what(); return -1; }
}

extern "C" void *fastllm_mxfp4_tp8_create(const void *const *gate, const void *const *down, const int *shifts,
        void *workspace, size_t bytes) {
    try {
        const void *peers[] = {workspace};
        return LocalTPMega::create(gate, down, workspace, bytes, peers, 0, shifts);
    } catch (const std::exception &e) { error = e.what(); return nullptr; }
}

namespace {
// Inverse of pack(): restore eight E2M1 values per thread and one UE8M0
// scale per K32 group. Gate/up rows are interleaved only in the packed tile.
template<int N, int K, bool Gate>
__global__ void restoreExpertWeights(const uint8_t *packed, const float *globals, uint8_t *output) {
    constexpr size_t bytes = N * K / 32 * 17;
    const int expert = blockIdx.z, row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (col >= K || row >= N) return;
    const int physical = Gate ? (row % (N / 2) / 8) * 16 + row % 8 + (row >= N / 2 ? 8 : 0) : row;
    const uint8_t *tile = packed + expert * bytes + ((physical / 128) * (K / 128) + col / 128) * 8704;
    const uint32_t word = *reinterpret_cast<const uint32_t *>(tile + (col % 128 / 32) * 2048 +
                                                             (physical % 128) * 16 + col % 32 / 2);
    // pack() groups the eight sign bits separately from their magnitudes.
    const uint32_t signs = ((word >> 4) & 0x8u) | ((word >> 8) & 0x80u) |
                           ((word >> 12) & 0x800u) | ((word >> 16) & 0x8000u) |
                           ((word << 16) & 0x80000u) | ((word << 12) & 0x800000u) |
                           ((word << 8) & 0x8000000u) | ((word << 4) & 0x80000000u);
    auto *dst = output + expert * bytes;
    reinterpret_cast<uint32_t *>(dst)[row * (K / 8) + col / 8] = (word & 0x77777777u) | signs;
    if (col % 32 == 0)
        dst[N * K / 2 + row * (K / 32) + col / 32] =
            tile[8192 + (physical % 128) * 4 + col % 128 / 32] + ilogbf(globals[expert]);
}
}

extern "C" int fastllm_mxfp4_tp8_restore(void *layer, void *staging) {
    try {
        auto &l = *static_cast<LocalTPMega::Layer *>(layer);
        const dim3 threads(32, 8);
        auto *out = static_cast<uint8_t *>(staging);
        const auto *globals = static_cast<const float *>(l.globals.p);
        restoreExpertWeights<512, H, true><<<dim3(16, 64, 256), threads, 0, cudaStreamPerThread>>>(
            static_cast<const uint8_t *>(l.gate.p), globals, out);
        check(cudaGetLastError());
        restoreExpertWeights<H, 256, false><<<dim3(1, 512, 256), threads, 0, cudaStreamPerThread>>>(
            static_cast<const uint8_t *>(l.down.p), globals + 256, out + 256ull * (512 * H / 32 * 17));
        check(cudaGetLastError());
        return 1;
    } catch (const std::exception &e) { error = e.what(); return 0; }
}
extern "C" const char *fastllm_mxfp4_ep_error() { return error.c_str(); }
extern "C" int fastllm_mxfp4_ep_capacity() { return DECODE_CAP; }
extern "C" int fastllm_mxfp4_ep_prefill_capacity() { return MAIN_PREFILL_CAP; }
extern "C" size_t fastllm_mxfp4_ep_workspace_bytes(int ranks) {
    return ranks == 4 ? Mega<4>::bytes() : ranks == 8 ? Mega<8>::bytes() : 0;
}
extern "C" size_t fastllm_mxfp4_ep_draft_workspace(int ranks, int *prefillCapacity) {
    size_t bytes = ranks == 4 ? Mega<4, 128, 3>::bytes() : ranks == 8 ? Mega<8, 128, 3>::bytes() : 0;
    if (prefillCapacity) *prefillCapacity = bytes ? Mega<8, 128, 3>::PREFILL_CAP : 0;
    return bytes;
}
extern "C" int fastllm_mxfp4_ep_init(void *p, size_t bytes, const int *devices, int rank, int ranks) {
    try {
        // Initialization only clears the arena. Layer creation checks its exact geometry.
        const size_t required = fastllm_mxfp4_ep_draft_workspace(ranks, nullptr);
        int device; check(cudaGetDevice(&device));
        if (!required || !p || bytes < required || rank < 0 || rank >= ranks || !devices || devices[rank] != device)
            throw std::runtime_error("Invalid MXFP4 EP initialization");
        for (int r = 0; r < ranks; ++r) if (r != rank) {
            int accessible; check(cudaDeviceCanAccessPeer(&accessible, device, devices[r]));
            if (!accessible) throw std::runtime_error("MXFP4 EP requires all-pair peer access");
            auto s = cudaDeviceEnablePeerAccess(devices[r], 0);
            if (s == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError(); else check(s);
        }
        check(cudaMemset(p, 0, bytes)); check(cudaDeviceSynchronize()); return 1;
    } catch (const std::exception &e) { error = e.what(); return 0; }
}
extern "C" void *fastllm_mxfp4_ep_create_shape(const void *const *gate, const void *const *down,
        void *workspace, size_t bytes, const void *const *peers, int rank, int ranks, int experts, int topk) {
    try {
        if (experts == 128 && topk == 3 && ranks == 4) return Mega<4, 128, 3>::create(gate, down, workspace, bytes, peers, rank);
        if (experts == 128 && topk == 3 && ranks == 8) return Mega<8, 128, 3>::create(gate, down, workspace, bytes, peers, rank);
        if (experts != 256 || topk != 8) throw std::runtime_error("Unsupported SM90 MXFP4 expert geometry");
        if (ranks == 4) return Mega<4>::create(gate, down, workspace, bytes, peers, rank);
        if (ranks == 8) return Mega<8>::create(gate, down, workspace, bytes, peers, rank);
        throw std::runtime_error("MXFP4 EP requires four or eight ranks");
    } catch (const std::exception &e) { error = e.what(); return nullptr; }
}
extern "C" void *fastllm_mxfp4_ep_create(const void *const *gate, const void *const *down,
        void *workspace, size_t bytes, const void *const *peers, int rank, int ranks) {
    return fastllm_mxfp4_ep_create_shape(gate, down, workspace, bytes, peers, rank, ranks, 256, 8);
}
extern "C" int fastllm_mxfp4_tp8_run_routed(void *handle, const void *x, void *y,
        const float *probabilities, const float *bias, int rows) {
    try {
        if (!handle || !x || !y || !probabilities || !bias || rows < 1 || rows > kFastllmMxfp4LocalMaxRows)
            throw std::runtime_error("Invalid TP-local routed MegaMoE inputs");
        auto &l = *static_cast<LocalTPMega::Layer *>(handle);
        int device; check(cudaGetDevice(&device));
        if (device != l.device) throw std::runtime_error("MXFP4 TP device mismatch");
        LocalTPMega::runPlan<DECODE_CAP>(l,x,y,nullptr,probabilities,rows,rows,nullptr,SelectLocalRoutes{bias});
        return 1;
    } catch (const std::exception &e) { error = e.what(); return 0; }
}
extern "C" int fastllm_mxfp4_ep_run(void *handle, const void *x, void *y, const int32_t *idx,
        const float *scores, int rows, int commonRows, const int *live) {
    try {
        if (!handle) throw std::runtime_error("Missing MXFP4 EP handle");
        static_cast<Base *>(handle)->forward(x, y, idx, scores, rows, commonRows, live);
        return 1;
    } catch (const std::exception &e) { error = e.what(); return 0; }
}
extern "C" void fastllm_mxfp4_ep_destroy(void *handle) {
    if (!handle) return;
    int device; cudaGetDevice(&device); auto *p = static_cast<Base *>(handle);
    cudaSetDevice(p->device); delete p; cudaSetDevice(device);
}
