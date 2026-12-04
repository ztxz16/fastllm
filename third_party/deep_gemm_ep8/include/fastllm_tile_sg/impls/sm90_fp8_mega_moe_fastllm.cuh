// Generated FastLLM direct-weight TMA adaptation; based on installed DeepGEMM.
#pragma once

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

#include <cstdint>
#include <type_traits>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_tma.hpp>

#include <fastllm_tile_sg/common/math.cuh>
#include <fastllm_tile_sg/common/tma_copy.cuh>
#include <fastllm_tile_sg/common/utils.cuh>
#include <fastllm_tile_sg/comm/barrier.cuh>
#include <fastllm_tile_sg/layout/sym_buffer.cuh>
#include <fastllm_tile_sg/layout/mega_moe.cuh>
#include <fastllm_tile_sg/mma/sm90.cuh>
#include <fastllm_tile_sg/scheduler/mega_moe.cuh>
#include <fastllm_tile_sg/ptx/ld_st.cuh>
#include <fastllm_tile_sg/ptx/tma.cuh>
#include <fastllm_tile_sg/ptx/utils.cuh>
#include <fastllm_tile_sg/ptx/wgmma.cuh>
#define __CLION_IDE__

namespace fastllm_tile_sg {

template <float kActivationClamp>
__forceinline__ __device__ float sm90_fp8_mega_moe_clamp_gate(float x) {
    if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity())
        x = cute::min(x, kActivationClamp);
    return x;
}

template <float kActivationClamp>
__forceinline__ __device__ float sm90_fp8_mega_moe_clamp_up(float x) {
    if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity())
        x = cute::min(cute::max(x, -kActivationClamp), kActivationClamp);
    return x;
}

template <bool kFastMath>
__forceinline__ __device__ float sm90_fp8_mega_moe_silu(float x) {
    const float e = kFastMath ? __expf(-x) : expf(-x);
    const float sig = kFastMath ? math::fast_rcp(1.0f + e) : 1.0f / (1.0f + e);
    return x * sig;
}

template <bool kFastMath, float kActivationClamp>
__forceinline__ __device__ float sm90_fp8_mega_moe_swiglu(float g, float u) {
    g = sm90_fp8_mega_moe_clamp_gate<kActivationClamp>(g);
    u = sm90_fp8_mega_moe_clamp_up<kActivationClamp>(u);
    return sm90_fp8_mega_moe_silu<kFastMath>(g) * u;
}

__forceinline__ __device__ void sm90_fp8_mega_moe_get_e4m3_sf_and_sf_inv(
    const float2& amax, float2& sf, float2& sf_inv) {
    constexpr float kScale = 1.0f / 448.0f;
    const auto scaled = make_float2(__fmul_rn(amax.x, kScale), __fmul_rn(amax.y, kScale));
    const auto exp_x = math::fast_log2_ceil(scaled.x);
    const auto exp_y = math::fast_log2_ceil(scaled.y);
    sf.x = math::fast_pow2(exp_x), sf_inv.x = math::fast_pow2(-exp_x);
    sf.y = math::fast_pow2(exp_y), sf_inv.y = math::fast_pow2(-exp_y);
}

template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t L1_SHAPE_N, uint32_t L1_SHAPE_K,
          uint32_t L2_SHAPE_N, uint32_t L2_SHAPE_K,
          uint32_t kNumExpertsPerRank,
          uint32_t kNumExpertsPerWave,
          uint32_t kNumSMs, uint32_t kNumRanks,
          uint32_t kNumExpertsPerLane,
          uint32_t kNumL1BlockNs, uint32_t kNumL2BlockNs,
          uint32_t kNumL1BlockKs, uint32_t kNumL2BlockKs,
          typename WorkspaceT, bool kPackTail, bool kRotateAlignedL2, typename L1Func, typename L2Func>
CUTLASS_DEVICE void sm90_fp8_mega_moe_for_each_block_split(
    sched::LegacyMegaMoEScheduler<BLOCK_M, BLOCK_N, BLOCK_K,
                            L1_SHAPE_N, L1_SHAPE_K,
                            L2_SHAPE_N, L2_SHAPE_K,
                            kNumExpertsPerRank,
                            kNumExpertsPerWave,
                            kNumSMs, kNumRanks,
                            kNumExpertsPerLane,
                            kNumL1BlockNs, kNumL2BlockNs,
                            kNumL1BlockKs, kNumL2BlockKs,
                            WorkspaceT, kPackTail, kRotateAlignedL2>& scheduler,
    L1Func&& l1_func, L2Func&& l2_func) {
    scheduler.fetch_expert_recv_count();
    scheduler.set_expert_idx(0);

    while (true) {
        CUTE_TIE_DECL(scheduler.get_next_block(), block_phase, current_local_expert_idx, m_block_idx, n_block_idx);
        if (block_phase == sched::BlockPhase::None)
            break;

        if (block_phase == sched::BlockPhase::Linear1) {
            l1_func(current_local_expert_idx, kNumL1BlockKs, m_block_idx, n_block_idx);
        } else {
            l2_func(current_local_expert_idx, kNumL2BlockKs, m_block_idx, n_block_idx);
        }
    }
}

// ============================================================================
// SM90 (Hopper) FP8 MegaMoE — full implementation
// ----------------------------------------------------------------------------
// Pipeline (cluster=1, no TMA multicast):
//   * Dispatch warps: pull tokens (FP8) and SF (per-128 channel float) from
//     remote ranks via NVLink into the local L1 pool.
//   * GEMM TMA-load warps (1 for A+SFA, 1 for B+SFB) feed the pipeline stages.
//   * Math warpgroups (totalling kNumEpilogueThreads) consume each
//     stage with WGMMA, accumulate into registers, then run the epilogue:
//       - L1 (Linear1): SwiGLU with gate/up granularity-8 interleaved layout,
//         per-row amax over each output-SF group, FP8 e4m3 quantize, stage
//         through SMEM, then TMA store to local L1 output buffer.
//         The per-row SF is written as a *float* into the L2-acts SF buffer at
//         per-64 K granularity (one SF per L1 N block), so each block is fully
//         self-contained and no cross-CTA amax synchronisation is needed.
//       - L2 (Linear2): BF16 cast of the GEMM output, stage through SMEM,
//         then NVLink scatter to remote combine buffers.
//   * After all GEMM blocks, the math warps run the COMBINE step (top-k
//     reduction in BF16) — ported verbatim from the SM100 kernel.
// ============================================================================

template <
    uint32_t kNumMaxTokensPerRank,
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumExperts, uint32_t kNumTopk,
    uint32_t kNumExpertsPerWave,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t kNumMaxPoolTokens,
    uint32_t kNumPaddedSFPoolTokens,
    uint32_t kNumStages,
    uint32_t kNumDispatchThreads, uint32_t kNumNonEpilogueThreads,
    uint32_t kNumEpilogueThreads,
    uint32_t kNumSMs, uint32_t kNumRanks,
    float kActivationClamp,
    bool kFastMath,
    uint32_t kEpilogueRegisterBudget,
    bool kReuseAccumAsFinal,
    bool kL2ArrivalCounter,
    bool kL2EpilogueRequiresFullSync,
    bool kSplitPhaseHotPath,
    bool kFP8SwapAB = false,
    bool kFuseInput = false,
    uint32_t L1_SHAPE_N = kIntermediateHidden * 2,
    uint32_t L1_SHAPE_K = kHidden,
    uint32_t L2_SHAPE_N = kHidden,
    uint32_t L2_SHAPE_K = kIntermediateHidden,
    uint32_t kNumDispatchWarps = kNumDispatchThreads / 32,
    uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32,
    uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32,
    uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4,
    uint32_t kNumThreads = kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads,
    uint32_t kNumTokensPerWarp = 32 / kNumTopk,
    uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks
>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, (kNumSMs > 78u ? 2 : 1)) void
sm90_fp8_mega_moe_impl(void* y,
                       int* cumulative_local_expert_recv_stats,
                       const uint32_t num_tokens,
                       const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer,
                       const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts,
                       const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf,
                       const cute::TmaDescriptor* tensor_map_l1_weights,
                       const float* const* __restrict__ l1_weights_sf,
                       const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output,
                       const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts,
                       const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf,
                       const cute::TmaDescriptor* tensor_map_l2_weights,
                       const float* const* __restrict__ l2_weights_sf,
                       const __nv_bfloat16* __restrict__ raw_x,
                       const int32_t* __restrict__ raw_topk_idx,
                       const float* __restrict__ raw_topk_weights,
                       const int* __restrict__ live_keys = nullptr) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900) and (__CUDA_ARCH__ < 1000)) or defined(__CLION_IDE__)
    using Barrier = cutlass::arch::ClusterTransactionBarrier;

    // =====================================================================
    // Template checks
    // =====================================================================
    DG_STATIC_ASSERT(kNumDispatchThreads >= 64 and kNumDispatchThreads % 64 == 0,
                     "Invalid number of dispatch threads");
    DG_STATIC_ASSERT(kNumNonEpilogueThreads == 64 or kNumNonEpilogueThreads == 128,
                     "Invalid number of GEMM TMA warps");
    DG_STATIC_ASSERT((kNumDispatchThreads + kNumNonEpilogueThreads) % 128 == 0,
                     "Math warpgroup start must be 128-thread aligned");
    DG_STATIC_ASSERT(kNumEpilogueThreads % 128 == 0, "Invalid number of math/epilogue threads");
    DG_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");
    DG_STATIC_ASSERT(BLOCK_M % 64 == 0 or (kFP8SwapAB and (BLOCK_M == 16 or BLOCK_M == 32)), "Token tile must fit the WGMMA layout");
    DG_STATIC_ASSERT(BLOCK_N == 128 or BLOCK_N == 256 or BLOCK_N == 512,
                     "SM90 MegaMoE supports CTA BLOCK_N=128/256/512");
    DG_STATIC_ASSERT(BLOCK_K == 128, "BLOCK_K is fixed to 128 (per-128 SF)");

    // =====================================================================
    // Thread / warp identification
    // =====================================================================
    const uint32_t sm_idx     = blockIdx.x;
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t warp_idx   = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx   = ptx::get_lane_idx();

    // Prefetch all TMA descriptors at the very beginning
    if (warp_idx == 0 and cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf);

        cute::prefetch_tma_descriptor(&tensor_map_l1_output);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf);

    }

    // =====================================================================
    // Workspaces and symmetric buffer slicing (mirror SM100 layout, except SF
    // for L2 activations uses per-64 K granularity)
    // =====================================================================
    constexpr uint32_t SF_BLOCK_M = math::constexpr_align(BLOCK_M, 128u);
    constexpr uint32_t SFA_TILE_STRIDE = math::constexpr_align(BLOCK_M, 32u);
    DG_STATIC_ASSERT(kFP8SwapAB and
                     ((BLOCK_N == 256 and (BLOCK_M == 16 or BLOCK_M == 32 or BLOCK_M == 64)) or
                      (BLOCK_N == 128 and (BLOCK_M == 16 or BLOCK_M == 32))),
                     "FastLLM requires N256 M16/M32/M64 or N128 M16/M32 swapAB");
    constexpr uint32_t kNumPoolBlocks = kNumMaxPoolTokens / BLOCK_M;
    DG_STATIC_ASSERT(kNumMaxPoolTokens % BLOCK_M == 0, "Invalid SM90 MegaMoE pool size");
    DG_STATIC_ASSERT(kNumPaddedSFPoolTokens >= kNumPoolBlocks * SF_BLOCK_M,
                     "Invalid SM90 MegaMoE SF pool capacity");

    const auto workspace = layout::SM90Workspace(
        sym_buffer.get_base_ptr(), kNumRanks, kNumExperts, kNumMaxTokensPerRank, kNumTopk);

    constexpr auto fp8_token_layout              = layout::Data(kHidden);
    constexpr auto bf16_token_layout             = layout::Data(kHidden * sizeof(nv_bfloat16));
    constexpr auto fp8_intermediate_token_layout = layout::Data(kIntermediateHidden);
    // Per-128 K float SF: 4 bytes per per-128 group => `kHidden / 32` bytes/token (same as SM100 packing)
    constexpr auto fp8_sf_layout                 = layout::Data(kHidden / 32);
    // Per-64 K float SF (SM90 only): 4 bytes per per-64 group => `kIntermediateHidden / 16` bytes/token
    constexpr auto fp8_intermediate_sf_layout    = layout::Data(kIntermediateHidden / 16);
    constexpr auto input_topk_idx_layout         = layout::Data(kNumTopk * sizeof(int64_t), false);
    constexpr auto input_topk_weights_layout     = layout::Data(kNumTopk * sizeof(float), false);
    constexpr auto l1_topk_weights_layout        = layout::Data(sizeof(float), false);

    // Registered input area
    const auto input_token_buffer        = layout::Buffer(fp8_token_layout, 1, kNumMaxTokensPerRank, workspace.get_end_ptr());
    const auto input_sf_buffer           = layout::Buffer(fp8_sf_layout, 1, kNumMaxTokensPerRank, input_token_buffer.get_end_ptr());
    const auto input_topk_idx_buffer     = layout::Buffer(input_topk_idx_layout, 1, kNumMaxTokensPerRank, input_sf_buffer.get_end_ptr());
    const auto input_topk_weights_buffer = layout::Buffer(input_topk_weights_layout, 1, kNumMaxTokensPerRank, input_topk_idx_buffer.get_end_ptr());

    // L1 input area
    const auto l1_token_buffer        = layout::Buffer(fp8_token_layout, 1, kNumMaxPoolTokens, input_topk_weights_buffer.get_end_ptr());
    const auto l1_sf_buffer           = layout::Buffer(fp8_sf_layout, 1, kNumPaddedSFPoolTokens, l1_token_buffer.get_end_ptr());
    const auto l1_topk_weights_buffer = layout::Buffer(l1_topk_weights_layout, 1, kNumMaxPoolTokens, l1_sf_buffer.get_end_ptr());

    // L2 input area
    const auto l2_token_buffer = layout::Buffer(fp8_intermediate_token_layout, 1, kNumMaxPoolTokens, l1_topk_weights_buffer.get_end_ptr());
    const auto l2_sf_buffer    = layout::Buffer(fp8_intermediate_sf_layout, 1, kNumPaddedSFPoolTokens, l2_token_buffer.get_end_ptr());

    // Combine input area
    const auto combine_token_buffer = layout::Buffer(bf16_token_layout, kNumTopk, kNumMaxTokensPerRank, l2_sf_buffer.get_end_ptr());

    // =====================================================================
    // GEMM data types and shape constants
    // =====================================================================
    using a_dtype_t = cutlass::float_e4m3_t;
    using b_dtype_t = cutlass::float_e4m3_t;
    constexpr bool kSplitNWarpgroups =
        (BLOCK_M == 64 or (kFP8SwapAB and (BLOCK_M == 16 or BLOCK_M == 32))) and kNumEpilogueWarpgroups > 1 and
        BLOCK_N % kNumEpilogueWarpgroups == 0 and
        ((BLOCK_N / kNumEpilogueWarpgroups == 64) or (BLOCK_N / kNumEpilogueWarpgroups == 128));
    constexpr bool kSplitMNWarpgroups =
        BLOCK_M == 128 and BLOCK_N == 256 and kNumEpilogueWarpgroups == 4;
    constexpr uint32_t kWarpgroupSplitM = kSplitNWarpgroups ? 1 :
        (kSplitMNWarpgroups ? 2 : kNumEpilogueWarpgroups);
    constexpr uint32_t kWarpgroupSplitN = kSplitNWarpgroups ? kNumEpilogueWarpgroups :
        (kSplitMNWarpgroups ? 2 : 1);
    constexpr uint32_t WG_BLOCK_M = kFP8SwapAB and BLOCK_M <= 32 ? 64 : BLOCK_M / kWarpgroupSplitM;
    constexpr uint32_t WG_BLOCK_N = BLOCK_N / kWarpgroupSplitN;
    constexpr uint32_t kNumCombineWarps = kNumEpilogueWarps;
    using L1WGMMA   = typename mma::sm90::FP8MMASelector<WG_BLOCK_N>::type;  // M=64, N=WG_BLOCK_N, K=32
    using L2WGMMA   = typename mma::sm90::FP8MMASelector<WG_BLOCK_N>::type;
    constexpr uint32_t kL1OutputArrivalParts = 1;
    static_assert(L1WGMMA::M == 64 and L1WGMMA::N == WG_BLOCK_N and L1WGMMA::K == 32,
                  "Unexpected WGMMA shape");
    DG_STATIC_ASSERT(kWarpgroupSplitM * kWarpgroupSplitN == kNumEpilogueWarpgroups,
                     "Invalid warpgroup split");
    DG_STATIC_ASSERT(WG_BLOCK_M == L1WGMMA::M,
                     "Each warpgroup must run exactly one WGMMA-M tile");
    DG_STATIC_ASSERT(kNumCombineWarps <= kNumEpilogueWarps,
                     "Combine warp count must fit in epilogue warps");

    // Cluster=1 -> no multicast, A/B are loaded full-sized
    constexpr uint32_t LOAD_BLOCK_M    = BLOCK_M;
    constexpr uint32_t LOAD_BLOCK_N    = BLOCK_N;
    constexpr uint32_t L1_OUT_BLOCK_N  = BLOCK_N / 2;  // post-SwiGLU
    constexpr uint32_t WG_L1_OUT_BLOCK_N = WG_BLOCK_N / 2;
    // When WG_L1_OUT_BLOCK_N < 64 the two N-split warpgroups jointly own a
    // single per-64 L2-acts SF group, so they must publish ONE shared SF slot
    // (k_sf_idx == n_block_idx) instead of one per warpgroup. The amax that
    // feeds that shared SF must be reduced across both warpgroups.
    constexpr bool kSplitNSharesSF = kSplitNWarpgroups and (WG_L1_OUT_BLOCK_N < 64);
    constexpr bool kSwapABEligible =
        kFP8SwapAB and (kSplitNWarpgroups or (kNumEpilogueWarpgroups == 1 and BLOCK_N == 128)) and
        (BLOCK_M == 16 or BLOCK_M == 32 or BLOCK_M == 64) and
        (WG_BLOCK_N == 64 or (kHidden == 4096 and kIntermediateHidden == 2048 and
                             BLOCK_M <= 64 and WG_BLOCK_N == 128)) and
        (BLOCK_N == 128 or BLOCK_N == 256);
    constexpr bool kSwapABActive = kSwapABEligible;
    constexpr uint32_t kSwapABTokenChunks = BLOCK_M / 8;
    constexpr uint32_t kSwapWeightHalves = WG_BLOCK_N / 64;
    constexpr uint32_t kSwapAccumPerHalf = BLOCK_M / 2;
    DG_STATIC_ASSERT(not kSwapABEligible or (BLOCK_M % 8 == 0),
                     "swapAB epilogue token chunks assume BLOCK_M is a multiple of 8");
    constexpr uint32_t kSwizzleAMode   = BLOCK_K * sizeof(a_dtype_t);   // 128
    constexpr uint32_t kSwizzleBMode   = BLOCK_K * sizeof(b_dtype_t);   // 128
    constexpr uint32_t kSwizzleCDMode  = 128;
    constexpr uint32_t kGranK          = 128;          // L1 acts SF, weights SF
    constexpr uint32_t kL2ActsSFGranK  = 64;           // L2 acts SF (per-64 K, SM90 only)
    // Keep FastLLM per-64 activation scales and two K64 accumulations.
    // SGLang's MiMo branch changes both quantization and accumulation.
    constexpr bool kContiguousL1Weight = kSwapABActive and (LOAD_BLOCK_N == 128 or LOAD_BLOCK_N == 256) and kSwapWeightHalves == 2;
    constexpr bool kMimo128SF = false;

    // =====================================================================
    // Shared memory layout
    // =====================================================================
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

    constexpr uint32_t SMEM_EXPERT_COUNT_SIZE =
        math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment);
    constexpr uint32_t SMEM_SEND_BUFFER_SIZE =
        math::constexpr_align(fp8_token_layout.get_num_bytes() * kNumDispatchWarps, kSharedMemoryAlignment);
    constexpr uint32_t SMEM_A_SIZE_PER_STAGE = LOAD_BLOCK_M * BLOCK_K * sizeof(a_dtype_t);
    constexpr uint32_t SMEM_B_SIZE_PER_STAGE = LOAD_BLOCK_N * BLOCK_K * sizeof(b_dtype_t);
    // SFA per-stage must be sized for the larger of L1 (BLOCK_M floats) and L2 (2*BLOCK_M floats per-64).
    constexpr uint32_t SMEM_SFA_SIZE_PER_STAGE =
        2 * SFA_TILE_STRIDE * sizeof(float);
    // Weight scales need no separate allocation; M32 MiMo uses the spare SFA group.
    constexpr uint32_t SMEM_SFB_SIZE_PER_STAGE = 0;
    constexpr bool kStageWeightSF = kMimo128SF and kSwapABActive and
        BLOCK_M == 32 and kSwapWeightHalves == 2;


    // CD output: max of L1 FP8 (BLOCK_M * (BLOCK_N/2) * 1 byte), L2 BF16
    // (BLOCK_M * BLOCK_N * 2 bytes), and the swapAB L1 FP32+FP8 staging
    // buffers. Split-M warpgroups own disjoint row slices; shared-SF split-N
    // warpgroups stage disjoint column slices into one CTA tile.
    constexpr uint32_t SMEM_CD_L1_SIZE = BLOCK_M * L1_OUT_BLOCK_N * sizeof(cutlass::float_e4m3_t);
    constexpr uint32_t SMEM_CD_L2_SIZE = BLOCK_M * BLOCK_N * sizeof(nv_bfloat16);
    constexpr uint32_t SMEM_CD_SWAP_L1_FP32_SIZE =
        kSwapABActive ? BLOCK_M * L1_OUT_BLOCK_N * sizeof(float) : 0;
    constexpr uint32_t SMEM_CD_SWAP_L1_FP8_SIZE =
        kSwapABActive ? BLOCK_M * L1_OUT_BLOCK_N * sizeof(cutlass::float_e4m3_t) : 0;
    constexpr uint32_t SMEM_CD_SWAP_L1_SIZE =
        kSwapABActive ? (SMEM_CD_SWAP_L1_FP32_SIZE + SMEM_CD_SWAP_L1_FP8_SIZE) : 0;
    constexpr uint32_t SMEM_CD_BASE_SIZE =
        SMEM_CD_L1_SIZE > SMEM_CD_L2_SIZE ? SMEM_CD_L1_SIZE : SMEM_CD_L2_SIZE;
    constexpr uint32_t SMEM_CD_SIZE    = math::constexpr_align(
        SMEM_CD_BASE_SIZE > SMEM_CD_SWAP_L1_SIZE ? SMEM_CD_BASE_SIZE : SMEM_CD_SWAP_L1_SIZE,
        kSharedMemoryAlignment);

    constexpr uint32_t SMEM_BEFORE_BARRIER_SIZE =
        SMEM_EXPERT_COUNT_SIZE + SMEM_SEND_BUFFER_SIZE + SMEM_CD_SIZE +
        kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE);

    // SMEM pointers
    auto smem_expert_count = reinterpret_cast<uint32_t*>(smem_buffer);
    const auto smem_send_buffers = layout::Buffer(
        fp8_token_layout, kNumDispatchWarps, 1,
        math::advance_ptr(smem_buffer, SMEM_EXPERT_COUNT_SIZE));

    auto smem_gemm_base = math::advance_ptr(
        smem_buffer, SMEM_EXPERT_COUNT_SIZE + SMEM_SEND_BUFFER_SIZE);

    // CD output is shared by L1 (FP8) and L2 (BF16); reinterpret-cast as needed.
    auto smem_cd_l1 = reinterpret_cast<cutlass::float_e4m3_t*>(smem_gemm_base);
    auto smem_cd_l2 = reinterpret_cast<nv_bfloat16*>(smem_gemm_base);
    auto smem_cd_swap_l1_fp32 = reinterpret_cast<float*>(smem_gemm_base);
    auto smem_cd_swap_l1_fp8 = reinterpret_cast<cutlass::float_e4m3_t*>(
        math::advance_ptr(smem_gemm_base, SMEM_CD_SWAP_L1_FP32_SIZE));

    auto smem_a = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<a_dtype_t>(smem_gemm_base, SMEM_CD_SIZE + i * SMEM_A_SIZE_PER_STAGE);
    });
    auto smem_b = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<b_dtype_t>(smem_gemm_base, SMEM_CD_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE);
    });
    auto sf_start_ptr = math::advance_ptr<uint8_t>(smem_gemm_base,
        SMEM_CD_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE));
    auto smem_sfa = utils::PatternVisitor([=](const uint32_t& i) {
        return reinterpret_cast<float*>(sf_start_ptr + i * SMEM_SFA_SIZE_PER_STAGE);
    });

    // Barriers follow the activation-scale storage.
    auto barrier_start_ptr = reinterpret_cast<Barrier*>(
        sf_start_ptr + kNumStages * SMEM_SFA_SIZE_PER_STAGE);
    auto dispatch_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + i; });
    auto full_barriers     = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kNumDispatchWarps + i; });
    auto empty_barriers    = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kNumDispatchWarps + kNumStages + i; });
    auto combine_barriers  = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + kNumDispatchWarps + kNumStages * 2 + i; });

    constexpr uint32_t kDynRingSize = 8u;
    constexpr uint32_t kDynEndTask  = 0xffffffffu;
    __shared__ uint32_t s_dyn_task[kDynRingSize];
    __shared__ uint32_t s_dyn_ver[kDynRingSize];


    if constexpr (kFuseInput) {
        DG_STATIC_ASSERT(kHidden == 4096 and kIntermediateHidden == 2048 and kNumTopk == 8,
                         "Fused input is restricted to the MiMo FP8 shape");
        DG_STATIC_ASSERT(kNumThreads % 32 == 0, "Quantizer groups require whole warps");
        constexpr uint32_t kVec = 8, kVecPerToken = kHidden / kVec;
        constexpr uint32_t kThreadsPerGroup = 128 / kVec;
        for (uint32_t v = sm_idx * kNumThreads + thread_idx;
             v < num_tokens * kVecPerToken; v += kNumSMs * kNumThreads) {
            if (live_keys && __ldg(live_keys + (v / kVecPerToken)) <= 0) continue;
            uint4 bits = reinterpret_cast<const uint4*>(raw_x)[v];
            const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(&bits);
            float vals[kVec], local_max = 0.0f;
            #pragma unroll
            for (uint32_t i = 0; i < kVec / 2; ++i) {
                const float2 f = __bfloat1622float2(pairs[i]);
                vals[2 * i] = f.x;
                vals[2 * i + 1] = f.y;
                local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
            local_max = math::warp_reduce<kThreadsPerGroup, false>(
                local_max, math::ReduceMax<float>{});
            const float absmax = fmaxf(local_max, 1e-10f);
            const float raw_scale = absmax / 448.0f;
            const float inv_scale = 1.0f / raw_scale;
            uint64_t packed = 0;
            #pragma unroll
            for (uint32_t i = 0; i < kVec / 2; ++i) {
                const __nv_fp8x2_storage_t fp8x2 = __nv_cvt_float2_to_fp8x2(
                    make_float2(vals[2 * i] * inv_scale, vals[2 * i + 1] * inv_scale),
                    __NV_SATFINITE, __NV_E4M3);
                packed |= static_cast<uint64_t>(fp8x2) << (16u * i);
            }
            input_token_buffer.get_base_ptr<uint64_t>()[v] = packed;
            if (v % kThreadsPerGroup == 0)
                input_sf_buffer.get_base_ptr<float>()[v / kThreadsPerGroup] = raw_scale;
        }
        for (uint32_t i = sm_idx * kNumThreads + thread_idx;
             i < num_tokens * kNumTopk; i += kNumSMs * kNumThreads) {
            const uint32_t tok = i / kNumTopk;
            const bool valid = !live_keys || __ldg(live_keys + tok) > 0;
            input_topk_idx_buffer.get_base_ptr<int64_t>()[i] = valid ? __ldg(raw_topk_idx + i) : -1;
            input_topk_weights_buffer.get_base_ptr<float>()[i] = valid ? __ldg(raw_topk_weights + i) : 0.0f;
        }
        // The existing CTA barrier publishes these stores to dispatch threads.
        // Dispatch reads raw IDs until its grid/NVLink barriers publish all inputs.
    }

    // =====================================================================
    // Initialization
    // =====================================================================
    if (warp_idx == 0) {
        // Clean expert-count shared memory
        #pragma unroll
        for (uint32_t i = lane_idx; i < kNumExperts; i += 32)
            ptx::st_shared(smem_expert_count + i, 0u);
    } else if (warp_idx == 1) {
        // Init dispatch m-barriers
        #pragma unroll
        for (uint32_t i = lane_idx; i < kNumDispatchWarps; i += 32)
            dispatch_barriers[i]->init(1);
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 2) {
        // Init GEMM full/empty barriers, combine barriers, and dynamic task ring
        if (lane_idx < kDynRingSize)
            ptx::st_shared(&s_dyn_ver[lane_idx], 0u);
        if (cute::elect_one_sync()) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumStages; ++ i) {
                // Two producer warps (A+SFA loader, B+SFB loader) each call
                // `arrive_and_expect_tx` per stage, so init count must be 2.
                full_barriers[i]->init(2);
                // Staged scalar loads are released by every consumer thread.
                empty_barriers[i]->init(kStageWeightSF ? kNumEpilogueThreads : kNumEpilogueWarps);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumCombineWarps * 2; ++ i)
                combine_barriers[i]->init(1);
        }
        cutlass::arch::fence_barrier_init();
    }
    __syncthreads();

    // =====================================================================
    // Scheduler (cluster=1)
    // =====================================================================
    constexpr uint32_t kNumExpertsPerLane = math::constexpr_ceil_div(kNumExpertsPerRank, 32u);
    constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
    constexpr uint32_t kNumL2BlockNs = L2_SHAPE_N / BLOCK_N;
    constexpr uint32_t kNumL1BlockKs = L1_SHAPE_K / BLOCK_K;
    constexpr uint32_t kNumL2BlockKs = L2_SHAPE_K / BLOCK_K;
    auto scheduler = sched::LegacyMegaMoEScheduler<
        BLOCK_M, BLOCK_N, BLOCK_K,
        L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K,
        kNumExpertsPerRank, kNumExpertsPerWave,
        kNumSMs, kNumRanks,
        kNumExpertsPerLane, kNumL1BlockNs, kNumL2BlockNs,
        kNumL1BlockKs, kNumL2BlockKs,
        layout::SM90Workspace,
        kMimo128SF and kFP8SwapAB and BLOCK_M == 64 and kNumEpilogueThreads == 256 and
        kNumExpertsPerRank == 32 and kNumExpertsPerWave == 32,
        kSwapABActive and (BLOCK_M == 32 or BLOCK_M == 64) and kNumSMs == 78 and
        kNumExpertsPerRank == 32 and kNumExpertsPerWave == 32>(workspace);

    constexpr bool kDynamicSched =
        kContiguousL1Weight and kSwapABActive and not kMimo128SF and
        kSplitPhaseHotPath and (BLOCK_M == 16 or BLOCK_M == 32 or BLOCK_M == 64) and
        kNumExpertsPerRank == 32 and kNumExpertsPerWave == 32 and
        kNumL1BlockNs == kNumL2BlockNs;

    // Pipeline state shared by TMA loaders and math warpgroups
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    // Intra-SM barrier indices (mirroring SM100)
    constexpr uint32_t kDispatchBarrierIdx              = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx  = 1;
    constexpr uint32_t kEpilogueFullBarrierIdx          = 2;
    constexpr uint32_t kEpilogueWGBarrierStartIdx       = 3;

    // Cross-rank NVLink barrier tags
    constexpr uint32_t kBeforeDispatchPullBarrierTag    = 1;
    constexpr uint32_t kBeforeCombineReduceBarrierTag   = 2;
    constexpr uint32_t kAfterWorkspaceCleanBarrierTag   = 3;

    // Register reconfiguration counts (chosen to fit in 64512 reg budget).
    // For the 256-epilogue-thread split-N decode path:
    //   64*48 + 64*40 + 256*168 = 48640 <= 64512.
    // For the 512-epilogue-thread split-MN path, trim dispatch and loader roles
    // so launch bounds still leave enough WGMMA registers.
    // Reduced-thread decode (kNumThreads<=256) raises the launch-bounds
    // register ceiling to 65536/256=256; grant the epilogue warpgroup the full
    // 256 so the accumulator double-buffer fits without spilling.
    //   64*48 + 64*40 + 128*256 = 38400 <= 64512.
    constexpr uint32_t kNumEpilogueRegisters    =
        kEpilogueRegisterBudget == 0 ?
            (kNumEpilogueThreads == 512 ? 112 :
                (kNumEpilogueThreads == 256 ? 216 :
                    (kNumSMs > 78u ? 192 : (kNumThreads <= 256u ? 256 : 208)))) :
            kEpilogueRegisterBudget;
    // Balanced warpgroup-0 dealloc (72 regs for all 128 dispatch/TMA threads)
    // eliminates dispatch-loop spills while granting 216 regs to math warpgroups:
    //   128*72 + 256*216 = 64512.
    constexpr uint32_t kNumDispatchRegisters =
        kNumEpilogueThreads == 512 ? 32 : (kNumSMs > 78u ? 56 : 72);
    constexpr uint32_t kNumNonEpilogueRegisters =
        kNumEpilogueThreads == 512 ? 24 : (kNumSMs > 78u ? 56 : 72);
    constexpr uint32_t kMaxRegsPerCTA = kNumSMs > 78u ? 32256u : 64512u;
    DG_STATIC_ASSERT(kNumDispatchRegisters * kNumDispatchThreads +
                     kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
                     kNumEpilogueRegisters * kNumEpilogueThreads <= kMaxRegsPerCTA,
                     "Too many registers");

    constexpr uint32_t kDispatchGridSyncIndex = 0;
    constexpr uint32_t kEpilogueGridSyncIndex = 1;

    // =====================================================================
    // ROLE 1: DISPATCH WARPS
    //   Mirrors SM100 dispatch with two changes:
    //     * SF is per-128 channel float (no UTCCP transpose). We store the
    //       remote per-token SF directly into the local L1 SF buffer in
    //       MN-major layout: `local_sf[k_chunk * num_padded_sf_pool_tokens + token_idx]`.
    //     * The "token_idx_in_expert" → SF token index is now the simple
    //       per-block linear mapping (no 4×32 transpose).
    // =====================================================================
    if (warp_idx < kNumDispatchWarps) {
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();

        DG_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");
        constexpr uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;
        const auto read_topk_idx = [&](const auto& process) {
            #pragma unroll
            for (uint32_t i = (sm_idx * kNumDispatchWarps + warp_idx) * kNumTokensPerWarp;
                 i < num_tokens;
                 i += kNumSMs * kNumDispatchWarps * kNumTokensPerWarp) {
                int expert_idx = -1;
                const uint32_t tok = i + (lane_idx / kNumTopk);
                if (tok < num_tokens and lane_idx < kNumActivateLanes) {
                    if constexpr (kFuseInput)
                        expert_idx = (!live_keys || __ldg(live_keys + tok) > 0)
                            ? __ldg(raw_topk_idx + i * kNumTopk + lane_idx) : -1;
                    else
                        expert_idx = static_cast<int>(
                            __ldg(input_topk_idx_buffer.get_base_ptr<int64_t>() + i * kNumTopk + lane_idx));
                    if (expert_idx >= 0)
                        process(i * kNumTopk + lane_idx, expert_idx);
                }
                __syncwarp();
            }
        };

        // Count tokens per expert, stake out global offsets (only non-zero experts),
        // and write remote source token-topk indices. Skip SMs with zero assigned tokens.
        if (sm_idx * kNumDispatchWarps * kNumTokensPerWarp < num_tokens) {
            read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
                atomicAdd_block(smem_expert_count + expert_idx, 1);
            });
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

            // Stake out per-expert SM offsets via global atomic (only non-zero counts)
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
                const uint32_t cnt = smem_expert_count[i];
                if (cnt > 0u) {
                    smem_expert_count[i] = static_cast<uint32_t>(
                        ptx::atomic_add(workspace.get_expert_send_count_ptr(i), static_cast<uint64_t>(cnt)));
                }
            }
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

            // Write source token-topk indices to remote ranks
            read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
                const auto dst_rank_idx = expert_idx / kNumExpertsPerRank;
                const auto dst_slot_idx = atomicAdd_block(smem_expert_count + expert_idx, 1);
                const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                    expert_idx % kNumExpertsPerRank, sym_buffer.rank_idx, dst_slot_idx);
                *sym_buffer.map(dst_ptr, dst_rank_idx) = token_topk_idx;
            });
        }

        if (num_tokens > 0u) {
            comm::grid_sync<kNumSMs, kDispatchGridSyncIndex>(
                workspace, sm_idx, thread_idx,
                [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); }
            );
        }

        // Parallelize remote expert count broadcast across kNumRanks SMs (1 SM per destination rank)
        for (uint32_t dst_rank_idx = sm_idx; dst_rank_idx < kNumRanks; dst_rank_idx += kNumSMs) {
            #pragma unroll
            for (uint32_t dst_local_expert_idx = thread_idx; dst_local_expert_idx < kNumExpertsPerRank;
                 dst_local_expert_idx += kNumDispatchThreads) {
                const uint32_t i = dst_rank_idx * kNumExpertsPerRank + dst_local_expert_idx;
                const uint64_t count = num_tokens > 0u ? (*workspace.get_expert_send_count_ptr(i) & 0xffffffffull) : 0ull;
                *sym_buffer.map(
                    workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx),
                    dst_rank_idx) = count;
                ptx::atomic_add_sys(
                    sym_buffer.map(workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx),
                    (static_cast<uint64_t>(kNumSMs) << 32) | count);
            }
        }
        ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads,
                             kDispatchGridSyncIndex, kBeforeDispatchPullBarrierTag>(
            workspace, sym_buffer, sm_idx, thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
            true, true);

        // Remote generic stores are acquired above; TMA uses the async proxy.
        if constexpr (kFuseInput)
            asm volatile("fence.proxy.async.global;" ::: "memory");

        // Sync with epilogue warps before pulling tokens.
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Token / SF pull loop
        uint32_t pull_mbarrier_phase = 0;
        const auto pull_buffer = smem_send_buffers.get_rank_buffer(warp_idx).get_data_buffer(0);
        const auto pull_mbarrier = dispatch_barriers[warp_idx];

        scheduler.fetch_expert_recv_count();

        constexpr uint32_t kNumRanksPerLane = math::constexpr_ceil_div(kNumRanks, 32u);
        int      current_expert_idx = -1;
        uint32_t stored_rank_count[kNumRanksPerLane] = {};
        uint32_t expert_start_idx = 0, expert_end_idx = 0;
        uint32_t expert_pool_block_offset = 0;

        constexpr uint32_t kNumGlobalWarps = kNumSMs * kNumDispatchWarps;
        for (uint32_t token_idx = sm_idx * kNumDispatchWarps + warp_idx; ; token_idx += kNumGlobalWarps) {
                int old_expert_idx = current_expert_idx;
                while (token_idx >= expert_end_idx) {
                    if (++ current_expert_idx >= kNumExpertsPerRank)
                        break;
                    expert_pool_block_offset += math::ceil_div(expert_end_idx - expert_start_idx, BLOCK_M);
                    expert_start_idx = expert_end_idx;
                    expert_end_idx += scheduler.get_num_tokens(current_expert_idx);
                }
                if (current_expert_idx >= kNumExpertsPerRank)
                    break;

                if (old_expert_idx != current_expert_idx) {
                    old_expert_idx = current_expert_idx;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                        const uint32_t j = i * 32 + lane_idx;
                        stored_rank_count[i] = j < kNumRanks ?
                            static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(j, current_expert_idx)) : 0;
                    }
                }

                // Round-robin rank selection (identical to SM100)
                uint32_t current_rank_in_expert_idx;
                uint32_t remaining[kNumRanksPerLane];
                #pragma unroll
                for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                    remaining[i] = stored_rank_count[i];
                uint32_t offset = 0;
                uint32_t token_idx_in_expert = token_idx - expert_start_idx;
                uint32_t slot_idx = token_idx_in_expert;
                uint32_t token_idx_in_rank;
                while (true) {
                    uint32_t num_actives_in_lane = 0;
                    uint32_t min_in_lane = 0xffffffff;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                        num_actives_in_lane += remaining[i] > 0;
                        if (remaining[i] > 0)
                            min_in_lane = cute::min(min_in_lane, remaining[i]);
                    }
                    const uint32_t num_active_ranks = __reduce_add_sync(0xffffffff, num_actives_in_lane);
                    const uint32_t length = __reduce_min_sync(0xffffffff, min_in_lane);

                    const uint32_t num_round_tokens = length * num_active_ranks;
                    if (slot_idx < num_round_tokens) {
                        const uint32_t slot_idx_in_round = slot_idx % num_active_ranks;
                        uint32_t num_seen_ranks = 0;
                        current_rank_in_expert_idx = 0;
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumRanksPerLane; ++ i) {
                            const uint32_t mask = __ballot_sync(0xffffffff, remaining[i] > 0);
                            const uint32_t num_active_lanes = __popc(mask);
                            if (slot_idx_in_round >= num_seen_ranks and slot_idx_in_round < num_seen_ranks + num_active_lanes)
                                current_rank_in_expert_idx = i * 32 + __fns(mask, 0, slot_idx_in_round - num_seen_ranks + 1);
                            num_seen_ranks += num_active_lanes;
                        }
                        token_idx_in_rank = offset + (slot_idx / num_active_ranks);
                        break;
                    }
                    slot_idx -= num_round_tokens;
                    offset += length;
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumRanksPerLane; ++ i)
                        remaining[i] -= cute::min(remaining[i], length);
                }

                const uint32_t src_token_topk_idx = *workspace.get_src_token_topk_idx_ptr(
                    current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);
                const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
                const uint32_t src_topk_idx  = src_token_topk_idx % kNumTopk;

                const uint32_t pool_token_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert;

                // Pull token data. Overlap a remote TMA load with SF copy and
                // then use TMA store to materialize the local L1 input.
                if (cute::elect_one_sync()) {
                    ptx::tma_load_1d(
                        pull_buffer.get_base_ptr(),
                        sym_buffer.map(input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(),
                                       current_rank_in_expert_idx),
                        pull_mbarrier, kHidden);
                    ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kHidden);
                }
                __syncwarp();

                // Copy SF: per-128 K floats, written linearly (no UTCCP transpose).
                constexpr uint32_t kNumSFFloats = kHidden / 128;
                DG_STATIC_ASSERT(kNumSFFloats > 0 and kHidden % 128 == 0, "Invalid SF");
                const auto remote_sf_ptr = sym_buffer.map(
                    input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<float>(),
                    current_rank_in_expert_idx);
                const auto local_sf_ptr  = l1_sf_buffer.get_base_ptr<float>();
                const uint32_t pool_block_idx = expert_pool_block_offset + token_idx_in_expert / BLOCK_M;
                const uint32_t token_idx_in_block = token_idx_in_expert % BLOCK_M;
                const uint32_t sf_pool_token_idx = pool_block_idx * SF_BLOCK_M + token_idx_in_block;
                #pragma unroll
                for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumSFFloats, 32u); ++ i) {
                    const uint32_t j = i * 32 + lane_idx;
                    if (j < kNumSFFloats)
                        local_sf_ptr[j * kNumPaddedSFPoolTokens + sf_pool_token_idx] = remote_sf_ptr[j];
                }
                __syncwarp();

                if (cute::elect_one_sync()) {
                    const auto weight = *sym_buffer.map(
                        input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx,
                        current_rank_in_expert_idx);
                    *l1_topk_weights_buffer.get_data_buffer(pool_token_idx).get_base_ptr<float>() = weight;
                    *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                        {current_rank_in_expert_idx, src_token_idx, src_topk_idx};

                    ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);

                    ptx::tma_store_1d(
                        l1_token_buffer.get_data_buffer(pool_token_idx).get_base_ptr(),
                        pull_buffer.get_base_ptr(), pull_buffer.get_num_bytes());

                    cute::tma_store_arrive();
                    ptx::tma_store_wait<0>();
                    ptx::red_add_rel(
                        workspace.get_l1_arrival_count_ptr(pool_block_idx), 1);
                }
                __syncwarp();
            }

        // Cleanup workspace, overlapping with combine.
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        DG_STATIC_ASSERT(kNumSMs > 1, "Invalid SM count");
        if (sm_idx == 0) {
            if (thread_idx == 0)
                *workspace.get_dynamic_task_cursor_ptr() = 0u;
            if (num_tokens > 0u) {
                #pragma unroll
                for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads)
                    *workspace.get_expert_send_count_ptr(i) = 0;
            }
        } else {
            for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1) {
                const auto num_recv_tokens = static_cast<uint32_t>(
                    *workspace.get_expert_recv_count_sum_ptr(i));
                const auto num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);

                expert_pool_block_offset = scheduler.get_pool_block_offset(i);

                ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

                DG_STATIC_ASSERT(kNumDispatchWarps >= 2, "Not enough dispatch warps");
                if (warp_idx == 0) {
                    *workspace.get_expert_recv_count_sum_ptr(i) = 0;
                } else if (warp_idx == 1) {
                    if (cute::elect_one_sync() and cumulative_local_expert_recv_stats != nullptr)
                        ptx::red_add(cumulative_local_expert_recv_stats + i, static_cast<int>(num_recv_tokens));
                    __syncwarp();
                }

                for (uint32_t j = thread_idx; j < kNumRanks; j += kNumDispatchThreads)
                    *workspace.get_expert_recv_count_ptr(j, i) = 0;
                __syncwarp();

                for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads) {
                    *workspace.get_l1_arrival_count_ptr(expert_pool_block_offset + j) = 0;
                    *workspace.get_l2_arrival_mask_ptr(expert_pool_block_offset + j) = 0;
                }
                __syncwarp();
            }
        }

        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads,
                             kDispatchGridSyncIndex, kAfterWorkspaceCleanBarrierTag>(
            workspace, sym_buffer, sm_idx, thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
            true, false);

    // =====================================================================
    // ROLE 2: GEMM TMA LOAD warps (load A+SFA, B+SFB)
    //   Warps inside `kNumNonEpilogueThreads`: warp 0 loads A + SFA,
    //   warp 1 loads B.
    // =====================================================================
    } else if (warp_idx == kNumDispatchWarps) {
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        auto process_a_sfa_block = [&](const auto& block_phase,
                                       const uint32_t& local_expert_idx,
                                       const uint32_t& num_k_blocks,
                                       const uint32_t& m_block_idx, const uint32_t& n_block_idx) {
            const auto tensor_map_a_ptr = block_phase == sched::BlockPhase::Linear2
                ? &tensor_map_l2_acts : &tensor_map_l1_acts;
            const auto tensor_map_sfa_ptr = block_phase == sched::BlockPhase::Linear2
                ? &tensor_map_l2_acts_sf : &tensor_map_l1_acts_sf;

            const uint32_t pool_block_idx = scheduler.get_current_pool_block_offset() + m_block_idx;

            // Wait for the pool to be ready
            if (block_phase == sched::BlockPhase::Linear1) {
                const auto ptr = workspace.get_l1_arrival_count_ptr(pool_block_idx);
                const auto expected = scheduler.template get_valid_m<false>();
                while (ptx::ld_acq(ptr) != expected);
            } else {
                constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
                if constexpr (kL2ArrivalCounter) {
                    const auto ptr = reinterpret_cast<const uint32_t*>(
                        workspace.get_l2_arrival_mask_ptr(pool_block_idx));
                    const uint32_t active_m_wgs = math::ceil_div(
                        scheduler.template get_valid_m<false>(), WG_BLOCK_M);
                    const uint32_t expected =
                        kNumL1BlockNs * active_m_wgs * kWarpgroupSplitN * kL1OutputArrivalParts;
                    while (ptx::ld_acq(ptr) != expected);
                } else {
                    const auto ptr = workspace.get_l2_arrival_mask_ptr(pool_block_idx);
                    const uint64_t expected = (kNumL1BlockNs >= 64)
                        ? ~0ull : ((1ull << kNumL1BlockNs) - 1ull);
                    while (ptx::ld_acq_gpu(ptr) != expected);
                }
                // Direct generic global FP8 stores in L1 epilogue -> TMA async proxy read
                if (cute::elect_one_sync())
                    asm volatile("fence.proxy.async.global;" ::: "memory");
            }
            const uint32_t valid_m_a = scheduler.template get_valid_m<false>();
            const bool load_upper = (BLOCK_M == 64) and (valid_m_a > 32u);
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                empty_barriers[stage_idx]->wait(phase ^ 1);

                if (cute::elect_one_sync()) {
                    const uint32_t m_idx = pool_block_idx * BLOCK_M;
                    const uint32_t sfa_m_idx = pool_block_idx * SF_BLOCK_M;
                    const uint32_t k_idx = k_block_idx * BLOCK_K;

                    if constexpr (BLOCK_M == 64) {
                        // Adaptive 32-row activation TMA: load 4 KB for valid_m <= 32, 8 KB for 33..64.
                        tma::copy<BLOCK_K, 32, kSwizzleAMode, a_dtype_t>(
                            tensor_map_a_ptr, full_barriers[stage_idx], smem_a[stage_idx],
                            k_idx, m_idx, 1);
                        if (load_upper) {
                            tma::copy<BLOCK_K, 32, kSwizzleAMode, a_dtype_t>(
                                tensor_map_a_ptr, full_barriers[stage_idx], smem_a[stage_idx] + 32 * BLOCK_K,
                                k_idx, m_idx + 32, 1);
                        }
                        if (block_phase == sched::BlockPhase::Linear1) {
                            tma::copy<32, 1, 0, float>(
                                tensor_map_sfa_ptr, full_barriers[stage_idx], smem_sfa[stage_idx],
                                sfa_m_idx, k_block_idx, 1);
                            if (load_upper) {
                                tma::copy<32, 1, 0, float>(
                                    tensor_map_sfa_ptr, full_barriers[stage_idx], smem_sfa[stage_idx] + 32,
                                    sfa_m_idx + 32, k_block_idx, 1);
                            }
                            full_barriers[stage_idx]->arrive_and_expect_tx(
                                (load_upper ? 64u : 32u) * (BLOCK_K * sizeof(a_dtype_t) + sizeof(float)));
                        } else {
                            tma::copy<32, 1, 0, float>(
                                tensor_map_sfa_ptr, full_barriers[stage_idx], smem_sfa[stage_idx],
                                sfa_m_idx, k_block_idx * 2, 1);
                            if constexpr (not kMimo128SF) {
                                tma::copy<32, 1, 0, float>(
                                    tensor_map_sfa_ptr, full_barriers[stage_idx],
                                    smem_sfa[stage_idx] + SFA_TILE_STRIDE,
                                    sfa_m_idx, k_block_idx * 2 + 1, 1);
                            }
                            if (load_upper) {
                                tma::copy<32, 1, 0, float>(
                                    tensor_map_sfa_ptr, full_barriers[stage_idx], smem_sfa[stage_idx] + 32,
                                    sfa_m_idx + 32, k_block_idx * 2, 1);
                                if constexpr (not kMimo128SF) {
                                    tma::copy<32, 1, 0, float>(
                                        tensor_map_sfa_ptr, full_barriers[stage_idx],
                                        smem_sfa[stage_idx] + SFA_TILE_STRIDE + 32,
                                        sfa_m_idx + 32, k_block_idx * 2 + 1, 1);
                                }
                            }
                            full_barriers[stage_idx]->arrive_and_expect_tx(
                                (load_upper ? 64u : 32u) * (BLOCK_K * sizeof(a_dtype_t) + (kMimo128SF ? 1u : 2u) * sizeof(float)));
                        }
                    } else {
                        // TMA load A
                        tma::copy<BLOCK_K, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(
                            tensor_map_a_ptr, full_barriers[stage_idx], smem_a[stage_idx],
                            k_idx, m_idx, 1);

                        // TMA load SFA
                        if (block_phase == sched::BlockPhase::Linear1) {
                            tma::copy<BLOCK_M, 1, 0, float>(
                                tensor_map_sfa_ptr, full_barriers[stage_idx], smem_sfa[stage_idx],
                                sfa_m_idx, k_block_idx, 1);
                            full_barriers[stage_idx]->arrive_and_expect_tx(
                                SMEM_A_SIZE_PER_STAGE + BLOCK_M * sizeof(float));
                        } else {
                            tma::copy<BLOCK_M, 1, 0, float>(
                                tensor_map_sfa_ptr, full_barriers[stage_idx], smem_sfa[stage_idx],
                                sfa_m_idx, k_block_idx * 2, 1);
                            if constexpr (not kMimo128SF) {
                                tma::copy<BLOCK_M, 1, 0, float>(
                                    tensor_map_sfa_ptr, full_barriers[stage_idx],
                                    smem_sfa[stage_idx] + SFA_TILE_STRIDE,
                                    sfa_m_idx, k_block_idx * 2 + 1, 1);
                            }
                            full_barriers[stage_idx]->arrive_and_expect_tx(
                                SMEM_A_SIZE_PER_STAGE + (kMimo128SF ? 1 : 2) * BLOCK_M * sizeof(float));
                        }
                    }
                }
                __syncwarp();
            }
        };

        if constexpr (kDynamicSched) {
            scheduler.fetch_expert_recv_count();
            const uint32_t lane_tokens = scheduler.stored_num_tokens_per_expert[0];
            const uint32_t lane_m_blocks = math::ceil_div(lane_tokens, BLOCK_M);
            const uint32_t lane_incl_blocks = math::warp_inclusive_sum(lane_m_blocks, lane_idx);
            const uint32_t lane_excl_blocks = lane_incl_blocks - lane_m_blocks;
            const uint32_t total_m_blocks = __shfl_sync(0xffffffffu, lane_incl_blocks, 31);
            const uint32_t total_l1_tasks = total_m_blocks * kNumL1BlockNs;
            const uint32_t total_tasks = total_l1_tasks * 2u;
            uint32_t dyn_seq = 0u;
            while (true) {
                uint32_t task_id = kDynEndTask;
                if (total_tasks > 0u) {
                    if (cute::elect_one_sync()) {
                        const uint32_t claimed = ptx::atomic_add(workspace.get_dynamic_task_cursor_ptr(), 1u);
                        task_id = claimed < total_tasks ? claimed : kDynEndTask;
                    }
                    task_id = __shfl_sync(0xffffffffu, task_id, 0);
                }
                if (lane_idx == 0) {
                    const uint32_t slot = dyn_seq & (kDynRingSize - 1u);
                    ptx::st_shared(&s_dyn_task[slot], task_id);
                    asm volatile("st.release.cta.shared::cta.u32 [%0], %1;"
                                 :: "l"(__cvta_generic_to_shared(&s_dyn_ver[slot])), "r"(dyn_seq + 1u)
                                 : "memory");
                }
                ++dyn_seq;
                if (task_id == kDynEndTask)
                    break;
                const bool is_l2 = task_id >= total_l1_tasks;
                const uint32_t phase_task = is_l2 ? (task_id - total_l1_tasks) : task_id;
                const uint32_t global_m_block = phase_task / kNumL1BlockNs;
                const uint32_t n_block_idx = phase_task % kNumL1BlockNs;
                const bool is_owner = (global_m_block >= lane_excl_blocks) and (global_m_block < lane_incl_blocks);
                const uint32_t local_expert_idx = static_cast<uint32_t>(__ffs(__ballot_sync(0xffffffffu, is_owner)) - 1);
                const uint32_t pool_block_offset = __shfl_sync(0xffffffffu, lane_excl_blocks, local_expert_idx);
                const uint32_t expert_tokens = __shfl_sync(0xffffffffu, lane_tokens, local_expert_idx);
                const uint32_t m_block_idx = global_m_block - pool_block_offset;
                scheduler.current_local_expert_idx = local_expert_idx;
                scheduler.current_num_tokens = expert_tokens;
                scheduler.current_pool_block_offset = pool_block_offset;
                scheduler.m_block_idx = m_block_idx;
                scheduler.n_block_idx = n_block_idx;
                if (!is_l2) {
                    process_a_sfa_block(
                        std::integral_constant<sched::BlockPhase, sched::BlockPhase::Linear1>{},
                        local_expert_idx, kNumL1BlockKs, m_block_idx, n_block_idx);
                } else {
                    process_a_sfa_block(
                        std::integral_constant<sched::BlockPhase, sched::BlockPhase::Linear2>{},
                        local_expert_idx, kNumL2BlockKs, m_block_idx, n_block_idx);
                }
            }
        } else if constexpr (kSplitPhaseHotPath) {
            sm90_fp8_mega_moe_for_each_block_split(
                scheduler,
                [&](const uint32_t& local_expert_idx,
                    const uint32_t& num_k_blocks,
                    const uint32_t& m_block_idx, const uint32_t& n_block_idx) {
                    process_a_sfa_block(
                        std::integral_constant<sched::BlockPhase, sched::BlockPhase::Linear1>{},
                        local_expert_idx, num_k_blocks, m_block_idx, n_block_idx);
                },
                [&](const uint32_t& local_expert_idx,
                    const uint32_t& num_k_blocks,
                    const uint32_t& m_block_idx, const uint32_t& n_block_idx) {
                    process_a_sfa_block(
                        std::integral_constant<sched::BlockPhase, sched::BlockPhase::Linear2>{},
                        local_expert_idx, num_k_blocks, m_block_idx, n_block_idx);
                });
        } else {
            scheduler.for_each_block([&](const sched::BlockPhase& block_phase,
                                         const uint32_t& local_expert_idx,
                                         const uint32_t& num_k_blocks,
                                         const uint32_t& m_block_idx, const uint32_t& n_block_idx) {
                process_a_sfa_block(block_phase, local_expert_idx, num_k_blocks, m_block_idx, n_block_idx);
            });
        }

    } else if (warp_idx == kNumDispatchWarps + 1) {
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        auto process_b_block = [&](const sched::BlockPhase& block_phase,
                                   const uint32_t& local_expert_idx,
                                   const uint32_t& num_k_blocks,
                                   const uint32_t& m_block_idx, const uint32_t& n_block_idx) {
            const auto tensor_map_b_ptr =
                block_phase == sched::BlockPhase::Linear2 ? tensor_map_l2_weights + local_expert_idx : tensor_map_l1_weights + local_expert_idx;
            // Descriptors live in persistent device storage populated before launch; no per-tile acquire fence needed.

            const uint32_t shape_n = block_phase == sched::BlockPhase::Linear2 ? L2_SHAPE_N : L1_SHAPE_N;

            auto weight_cache_hint = cute::TMA::CacheHintSm90::EVICT_NORMAL;
            if constexpr (BLOCK_M <= 64) {
                if (scheduler.get_current_num_m_blocks() == 1)
                    weight_cache_hint = cute::TMA::CacheHintSm90::EVICT_FIRST;
            }

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                empty_barriers[stage_idx]->wait(phase ^ 1);

                if (cute::elect_one_sync()) {
                    const uint32_t n_idx = n_block_idx * BLOCK_N;
                    const uint32_t k_idx = k_block_idx * BLOCK_K;

                    // TMA load B
                    if (block_phase == sched::BlockPhase::Linear1) {
                        if constexpr (kContiguousL1Weight) {
                            const uint32_t gate_row = n_idx / 2;
                            tma::copy<BLOCK_K, LOAD_BLOCK_N / 2, kSwizzleBMode, b_dtype_t>(
                                tensor_map_b_ptr, full_barriers[stage_idx],
                                smem_b[stage_idx],
                                k_idx, gate_row, 1, 0, static_cast<uint64_t>(weight_cache_hint));
                            tma::copy<BLOCK_K, LOAD_BLOCK_N / 2, kSwizzleBMode, b_dtype_t>(
                                tensor_map_b_ptr, full_barriers[stage_idx],
                                smem_b[stage_idx] + (LOAD_BLOCK_N / 2) * BLOCK_K,
                                k_idx, gate_row + kIntermediateHidden, 1, 0, static_cast<uint64_t>(weight_cache_hint));
                        } else {
                            #pragma unroll
                            for (uint32_t slice = 0; slice < LOAD_BLOCK_N / 16; ++slice) {
                                const uint32_t gate_row = n_idx / 2 + slice * 8;
                                tma::copy<BLOCK_K, 8, kSwizzleBMode, b_dtype_t>(
                                    tensor_map_b_ptr, full_barriers[stage_idx],
                                    smem_b[stage_idx] + slice * 16 * BLOCK_K,
                                    k_idx, gate_row, 1);
                                tma::copy<BLOCK_K, 8, kSwizzleBMode, b_dtype_t>(
                                    tensor_map_b_ptr, full_barriers[stage_idx],
                                    smem_b[stage_idx] + (slice * 16 + 8) * BLOCK_K,
                                    k_idx, gate_row + kIntermediateHidden, 1);
                            }
                        }
                    } else if constexpr (LOAD_BLOCK_N <= 256) {
                        tma::copy<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t>(
                            tensor_map_b_ptr, full_barriers[stage_idx], smem_b[stage_idx],
                            k_idx, n_idx, 1, 0, static_cast<uint64_t>(weight_cache_hint));
                    } else {
                        DG_STATIC_ASSERT(LOAD_BLOCK_N % 256 == 0,
                                         "Large B tiles are loaded as 256-column TMA slices");
                        #pragma unroll
                        for (uint32_t b_slice_idx = 0; b_slice_idx < LOAD_BLOCK_N / 256; ++ b_slice_idx) {
                            tma::copy<BLOCK_K, 256, kSwizzleBMode, b_dtype_t>(
                                tensor_map_b_ptr, full_barriers[stage_idx],
                                smem_b[stage_idx] + b_slice_idx * 256 * BLOCK_K,
                                k_idx, n_idx + b_slice_idx * 256, 1);
                        }
                    }

                    if constexpr (kStageWeightSF) {
                        // MiMo loads only one SFA group; the second half is unused.
                        float first_sf, second_sf;
                        if (block_phase == sched::BlockPhase::Linear1) {
                            constexpr uint32_t kSFK = kHidden / 128;
                            constexpr uint32_t kSFGate = kIntermediateHidden / 128;
                            const float* base = l1_weights_sf[local_expert_idx] +
                                n_block_idx * kSFK + k_block_idx;
                            first_sf = __ldg(base);
                            second_sf = __ldg(base + kSFGate * kSFK);
                        } else {
                            constexpr uint32_t kSFK = kIntermediateHidden / 128;
                            const float* base = l2_weights_sf[local_expert_idx] +
                                n_block_idx * 2 * kSFK + k_block_idx;
                            first_sf = __ldg(base);
                            second_sf = __ldg(base + kSFK);
                        }
                        ptx::st_shared(smem_sfa[stage_idx] + SFA_TILE_STRIDE, first_sf);
                        ptx::st_shared(smem_sfa[stage_idx] + SFA_TILE_STRIDE + 1, second_sf);
                    }
                    full_barriers[stage_idx]->arrive_and_expect_tx(SMEM_B_SIZE_PER_STAGE);
                }
                __syncwarp();
            }
        };

        if constexpr (kDynamicSched) {
            scheduler.fetch_expert_recv_count();
            const uint32_t lane_tokens = scheduler.stored_num_tokens_per_expert[0];
            const uint32_t lane_m_blocks = math::ceil_div(lane_tokens, BLOCK_M);
            const uint32_t lane_incl_blocks = math::warp_inclusive_sum(lane_m_blocks, lane_idx);
            const uint32_t lane_excl_blocks = lane_incl_blocks - lane_m_blocks;
            const uint32_t total_m_blocks = __shfl_sync(0xffffffffu, lane_incl_blocks, 31);
            const uint32_t total_l1_tasks = total_m_blocks * kNumL1BlockNs;
            uint32_t dyn_seq = 0u;
            while (true) {
                uint32_t task_id = 0u;
                if (lane_idx == 0) {
                    const uint32_t slot = dyn_seq & (kDynRingSize - 1u);
                    const uint32_t want = dyn_seq + 1u;
                    uint32_t ver = 0u;
                    do {
                        asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];"
                                     : "=r"(ver) : "l"(__cvta_generic_to_shared(&s_dyn_ver[slot])) : "memory");
                    } while (ver != want);
                    task_id = ptx::ld_shared(&s_dyn_task[slot]);
                }
                task_id = __shfl_sync(0xffffffffu, task_id, 0);
                ++dyn_seq;
                if (task_id == kDynEndTask)
                    break;
                const bool is_l2 = task_id >= total_l1_tasks;
                const uint32_t phase_task = is_l2 ? (task_id - total_l1_tasks) : task_id;
                const uint32_t global_m_block = phase_task / kNumL1BlockNs;
                const uint32_t n_block_idx = phase_task % kNumL1BlockNs;
                const bool is_owner = (global_m_block >= lane_excl_blocks) and (global_m_block < lane_incl_blocks);
                const uint32_t local_expert_idx = static_cast<uint32_t>(__ffs(__ballot_sync(0xffffffffu, is_owner)) - 1);
                const uint32_t pool_block_offset = __shfl_sync(0xffffffffu, lane_excl_blocks, local_expert_idx);
                const uint32_t expert_tokens = __shfl_sync(0xffffffffu, lane_tokens, local_expert_idx);
                const uint32_t m_block_idx = global_m_block - pool_block_offset;
                scheduler.current_local_expert_idx = local_expert_idx;
                scheduler.current_num_tokens = expert_tokens;
                scheduler.current_pool_block_offset = pool_block_offset;
                scheduler.m_block_idx = m_block_idx;
                scheduler.n_block_idx = n_block_idx;
                process_b_block(is_l2 ? sched::BlockPhase::Linear2 : sched::BlockPhase::Linear1,
                                local_expert_idx, is_l2 ? kNumL2BlockKs : kNumL1BlockKs,
                                m_block_idx, n_block_idx);
            }
        } else {
            scheduler.for_each_block(process_b_block);
        }

    } else if (warp_idx < kNumDispatchWarps + kNumMMANonEpilogueWarps) {
        // Idle non-epilogue warps (kNumDispatchWarps+2, +3). They must still
        // participate in the warpgroup-collective `setmaxnreg.dec.sync.aligned`
        // so that the math warpgroup's `warpgroup_reg_alloc` can succeed.
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

    } else if (warp_idx >= kNumDispatchWarps + kNumMMANonEpilogueWarps) {
    // =====================================================================
    // ROLE 3: MATH WARPGROUPS (WGMMA + epilogue + combine)
    // =====================================================================
        cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();

        const uint32_t epilogue_warp_idx  = warp_idx - (kNumDispatchWarps + kNumMMANonEpilogueWarps);
        const uint32_t epilogue_wg_idx    = epilogue_warp_idx / 4;
        const uint32_t epilogue_thread_idx = epilogue_warp_idx * 32 + lane_idx;
        const uint32_t warp_idx_in_wg     = epilogue_warp_idx % 4;

        // WGMMA-output register layout helpers
        const uint32_t row_idx = lane_idx / 4;
        const uint32_t col_idx = lane_idx % 4;
        const uint32_t r_0 = warp_idx_in_wg * 16 + row_idx;
        const uint32_t r_1 = r_0 + 8;

        // When the two N-split warpgroups share a single per-64 SF group they
        // also stage into ONE shared row-major L1-output tile (stride
        // L1_OUT_BLOCK_N), each writing its own WG_L1_OUT_BLOCK_N-column half,
        // so a single combined TMA store matches the host descriptor box.
        constexpr uint32_t WG_SMEM_CD_L1_STRIDE_N =
            kSplitNSharesSF ? L1_OUT_BLOCK_N : WG_L1_OUT_BLOCK_N;
        constexpr uint32_t WG_SMEM_CD_L2_STRIDE_N = WG_BLOCK_N;

        // Sync with dispatch in the full communication path.
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        auto process_math_block = [&](const auto& block_phase,
                                      const uint32_t& local_expert_idx,
                                      const uint32_t& num_k_blocks,
                                      const uint32_t& m_block_idx, const uint32_t& n_block_idx) {
            const uint32_t valid_m = scheduler.template get_valid_m<false>();
            const uint32_t pool_block_idx = scheduler.get_current_pool_block_offset() + m_block_idx;
            const uint32_t m_idx = pool_block_idx * BLOCK_M;
            const uint32_t n_idx = n_block_idx * BLOCK_N;
            const uint32_t epilogue_wg_m_idx = epilogue_wg_idx / kWarpgroupSplitN;
            const uint32_t epilogue_wg_n_idx = epilogue_wg_idx - epilogue_wg_m_idx * kWarpgroupSplitN;
            const uint32_t wg_n_offset = epilogue_wg_n_idx * WG_BLOCK_N;
            const uint32_t wg_l1_out_n_offset = epilogue_wg_n_idx * WG_L1_OUT_BLOCK_N;
            const uint32_t row_base = epilogue_wg_m_idx * WG_BLOCK_M;
            const uint32_t row_offset_r0 = row_base + r_0;
            const uint32_t row_offset_r1 = row_base + r_1;
            const uint32_t sf_n_block_idx = (n_idx + wg_n_offset) / 128;
            const uint32_t smem_a_wg_offset = epilogue_wg_m_idx * WG_BLOCK_M * BLOCK_K;
            const uint32_t smem_b_wg_offset = epilogue_wg_n_idx * WG_BLOCK_N * BLOCK_K;
            // In the shared-tile case the WG stages into the joint L1-output tile
            // at its own column offset (row stride L1_OUT_BLOCK_N); otherwise each
            // WG owns a disjoint contiguous WG_BLOCK_M x WG_L1_OUT_BLOCK_N slice.
            const uint32_t smem_cd_l1_wg_offset = kSplitNSharesSF ? wg_l1_out_n_offset
                : (epilogue_wg_idx * WG_BLOCK_M * WG_L1_OUT_BLOCK_N);
            const uint32_t smem_cd_l2_wg_offset = epilogue_wg_idx * (kSwapABActive ? BLOCK_M : WG_BLOCK_M) * WG_BLOCK_N;
            const bool valid_r0 = row_offset_r0 < valid_m;
            const bool valid_r1 = row_offset_r1 < valid_m;

            // Fast zero-spill hybrid path for BM=64, BN=256:
            //   - valid_m <= 32: hoisted swapAB (m64n{8,16,24,32}k32) with <= 32-float accumulators
            //   - valid_m > 32:  normal WGMMA (L1: 2x m64n64k32 with in-register SwiGLU/FP8 quant;
            //                    L2: 1x m64n128k32 = 2x fewer WGMMAs + direct register NVLink scatter)
            constexpr bool kPhaseConstL1 = std::is_same_v<std::decay_t<decltype(block_phase)>,
                std::integral_constant<sched::BlockPhase, sched::BlockPhase::Linear1>>;
            constexpr bool kPhaseConstL2 = std::is_same_v<std::decay_t<decltype(block_phase)>,
                std::integral_constant<sched::BlockPhase, sched::BlockPhase::Linear2>>;
            if constexpr (kContiguousL1Weight and kSwapABActive and not kMimo128SF and
                          ((BLOCK_N == 256 and (BLOCK_M == 16 or BLOCK_M == 32 or BLOCK_M == 64) and kNumEpilogueThreads == 256) or
                           (BLOCK_N == 128 and (BLOCK_M == 16 or BLOCK_M == 32) and kNumEpilogueThreads == 128)) and
                          kHidden == 4096 and kIntermediateHidden == 2048 and
                          (kPhaseConstL1 or kPhaseConstL2)) {
                // Coalesced warp-wide weight scale prefetch (one __ldg per lane).
                float warp_sf0 = 0.0f, warp_sf1 = 0.0f;
                if constexpr (kPhaseConstL1) {
                    constexpr uint32_t sfk = kHidden / 128;
                    constexpr uint32_t gate_groups = kIntermediateHidden / 128;
                    const uint32_t l1_sf_n = (BLOCK_N == 128u) ? (n_block_idx >> 1) : n_block_idx;
                    const float* base = l1_weights_sf[local_expert_idx] + lane_idx;
                    warp_sf0 = __ldg(base + l1_sf_n * sfk);
                    warp_sf1 = __ldg(base + (gate_groups + l1_sf_n) * sfk);
                } else if (lane_idx < kIntermediateHidden / 128) {
                    warp_sf0 = __ldg(l2_weights_sf[local_expert_idx] +
                        sf_n_block_idx * (kIntermediateHidden / 128) + lane_idx);
                }

                if (valid_m <= 48u) {
                    auto run_small_swap = [&]<uint32_t N_SWAP>() {
                        using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                        constexpr uint32_t count = SwapWGMMA::kNumAccum;
                        constexpr uint32_t kChunks = N_SWAP / 8;
                        float acc[kSwapWeightHalves][count] = {};

                        for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                            full_barriers[stage_idx]->wait(phase);
                            if constexpr (kPhaseConstL1) {
                                const float gate_sf = __shfl_sync(0xffffffffu, warp_sf0, k_block_idx);
                                const float up_sf   = __shfl_sync(0xffffffffu, warp_sf1, k_block_idx);
                                float partial[2][count];
                                #pragma unroll
                                for (uint32_t part = 0; part < 2; ++part) {
                                    #pragma unroll
                                    for (uint32_t i = 0; i < count; ++i)
                                        ptx::warpgroup_fence_operand(partial[part][i]);
                                    ptx::warpgroup_arrive();
                                    const uint32_t b_row_off = (part * kWarpgroupSplitN + epilogue_wg_n_idx) * 64 * BLOCK_K;
                                    #pragma unroll
                                    for (uint32_t k = 0; k < BLOCK_K / SwapWGMMA::K; ++k) {
                                        const uint32_t offset = k * SwapWGMMA::K;
                                        auto a = mma::sm90::make_smem_desc(smem_b[stage_idx] + b_row_off + offset, 1);
                                        auto b = mma::sm90::make_smem_desc(smem_a[stage_idx] + offset, 1);
                                        SwapWGMMA::wgmma(a, b, partial[part], k);
                                    }
                                    ptx::warpgroup_commit_batch();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < count; ++i)
                                        ptx::warpgroup_fence_operand(partial[part][i]);
                                }
                                float sfa[kChunks * 2];
                                #pragma unroll
                                for (uint32_t i = 0; i < kChunks; ++i) {
                                    const uint32_t t0 = i * 8 + col_idx * 2, t1 = t0 + 1;
                                    sfa[i * 2 + 0] = t0 < valid_m ? ptx::ld_shared(smem_sfa[stage_idx] + t0) : 0.0f;
                                    sfa[i * 2 + 1] = t1 < valid_m ? ptx::ld_shared(smem_sfa[stage_idx] + t1) : 0.0f;
                                }
                                ptx::warpgroup_wait<1>();
                                #pragma unroll
                                for (uint32_t i = 0; i < kChunks; ++i) {
                                    const float s0 = sfa[i * 2 + 0] * gate_sf;
                                    const float s1 = sfa[i * 2 + 1] * gate_sf;
                                    acc[0][i * 4 + 0] += s0 * partial[0][i * 4 + 0];
                                    acc[0][i * 4 + 1] += s1 * partial[0][i * 4 + 1];
                                    acc[0][i * 4 + 2] += s0 * partial[0][i * 4 + 2];
                                    acc[0][i * 4 + 3] += s1 * partial[0][i * 4 + 3];
                                }
                                ptx::warpgroup_wait<0>();
                                if (lane_idx == 0) empty_barriers[stage_idx]->arrive();
                                #pragma unroll
                                for (uint32_t i = 0; i < kChunks; ++i) {
                                    const float s0 = sfa[i * 2 + 0] * up_sf;
                                    const float s1 = sfa[i * 2 + 1] * up_sf;
                                    acc[1][i * 4 + 0] += s0 * partial[1][i * 4 + 0];
                                    acc[1][i * 4 + 1] += s1 * partial[1][i * 4 + 1];
                                    acc[1][i * 4 + 2] += s0 * partial[1][i * 4 + 2];
                                    acc[1][i * 4 + 3] += s1 * partial[1][i * 4 + 3];
                                }
                            } else {
                                // Ring-pipelined 2-buffer L2 WGMMA: halves partial register footprint while
                                // keeping 2 WGMMA groups in flight and overlapping scaling with Tensor Cores.
                                const float l2_sf = __shfl_sync(0xffffffffu, warp_sf0, k_block_idx);
                                float partial[2][count];
                                auto issue_l2 = [&](uint32_t slot, uint32_t half, uint32_t grp) {
                                    #pragma unroll
                                    for (uint32_t i = 0; i < count; ++i)
                                        ptx::warpgroup_fence_operand(partial[slot][i]);
                                    ptx::warpgroup_arrive();
                                    #pragma unroll
                                    for (uint32_t k = 0; k < (BLOCK_K / 2) / SwapWGMMA::K; ++k) {
                                        const uint32_t offset = grp * (BLOCK_K / 2) + k * SwapWGMMA::K;
                                        auto a = mma::sm90::make_smem_desc(
                                            smem_b[stage_idx] + smem_b_wg_offset + half * 64 * BLOCK_K + offset, 1);
                                        auto b = mma::sm90::make_smem_desc(smem_a[stage_idx] + offset, 1);
                                        SwapWGMMA::wgmma(a, b, partial[slot], k);
                                    }
                                    ptx::warpgroup_commit_batch();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < count; ++i)
                                        ptx::warpgroup_fence_operand(partial[slot][i]);
                                };
                                float sfa[2][kChunks * 2];
                                issue_l2(0, 0, 0);
                                issue_l2(1, 1, 0);
                                #pragma unroll
                                for (uint32_t grp = 0; grp < 2; ++grp) {
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kChunks; ++i) {
                                        const uint32_t t0 = i * 8 + col_idx * 2, t1 = t0 + 1;
                                        const float a0 = t0 < valid_m ? ptx::ld_shared(smem_sfa[stage_idx] + grp * SFA_TILE_STRIDE + t0) : 0.0f;
                                        const float a1 = t1 < valid_m ? ptx::ld_shared(smem_sfa[stage_idx] + grp * SFA_TILE_STRIDE + t1) : 0.0f;
                                        sfa[grp][i * 2 + 0] = a0 * l2_sf;
                                        sfa[grp][i * 2 + 1] = a1 * l2_sf;
                                    }
                                }
                                auto accum_l2 = [&](uint32_t slot, uint32_t half, uint32_t grp) {
                                    #pragma unroll
                                    for (uint32_t i = 0; i < kChunks; ++i) {
                                        const float s0 = sfa[grp][i * 2 + 0];
                                        const float s1 = sfa[grp][i * 2 + 1];
                                        acc[half][i * 4 + 0] += s0 * partial[slot][i * 4 + 0];
                                        acc[half][i * 4 + 1] += s1 * partial[slot][i * 4 + 1];
                                        acc[half][i * 4 + 2] += s0 * partial[slot][i * 4 + 2];
                                        acc[half][i * 4 + 3] += s1 * partial[slot][i * 4 + 3];
                                    }
                                };
                                ptx::warpgroup_wait<1>();
                                accum_l2(0, 0, 0);
                                issue_l2(0, 0, 1);
                                ptx::warpgroup_wait<1>();
                                accum_l2(1, 1, 0);
                                issue_l2(1, 1, 1);
                                ptx::warpgroup_wait<1>();
                                accum_l2(0, 0, 1);
                                ptx::warpgroup_wait<0>();
                                if (lane_idx == 0) empty_barriers[stage_idx]->arrive();
                                accum_l2(1, 1, 1);
                            }
                        }

                        if constexpr (kPhaseConstL1) {
                            constexpr uint32_t kSwapFp32Rows = BLOCK_M == 16 ? 16u : (BLOCK_M == 32 ? 32u : 48u);
                            // Pad stride 64 -> 68 floats (16B aligned, 0 SMEM bank conflicts on store & float2 load)
                            constexpr uint32_t kSwapFp32Stride = WG_L1_OUT_BLOCK_N + 4u;
                            DG_STATIC_ASSERT(kWarpgroupSplitN * kSwapFp32Rows * kSwapFp32Stride * sizeof(float) <= SMEM_CD_SIZE,
                                             "Padded swapAB FP32 staging exceeds SMEM_CD_SIZE");
                            float* wg_fp32 = smem_cd_swap_l1_fp32 + epilogue_wg_n_idx * kSwapFp32Rows * kSwapFp32Stride;
                            #pragma unroll
                            for (uint32_t i = 0; i < kChunks; ++i) {
                                const uint32_t token_0 = i * 8 + col_idx * 2;
                                const uint32_t token_1 = token_0 + 1;
                                if (token_0 < valid_m) {
                                    wg_fp32[token_0 * kSwapFp32Stride + r_0] =
                                        sm90_fp8_mega_moe_swiglu<kFastMath, kActivationClamp>(acc[0][i * 4 + 0], acc[1][i * 4 + 0]);
                                    wg_fp32[token_0 * kSwapFp32Stride + r_1] =
                                        sm90_fp8_mega_moe_swiglu<kFastMath, kActivationClamp>(acc[0][i * 4 + 2], acc[1][i * 4 + 2]);
                                }
                                if (token_1 < valid_m) {
                                    wg_fp32[token_1 * kSwapFp32Stride + r_0] =
                                        sm90_fp8_mega_moe_swiglu<kFastMath, kActivationClamp>(acc[0][i * 4 + 1], acc[1][i * 4 + 1]);
                                    wg_fp32[token_1 * kSwapFp32Stride + r_1] =
                                        sm90_fp8_mega_moe_swiglu<kFastMath, kActivationClamp>(acc[0][i * 4 + 3], acc[1][i * 4 + 3]);
                                }
                            }
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                            auto sf_base_ptr = l2_sf_buffer.get_base_ptr<float>();
                            const uint32_t k_sf_idx = n_block_idx * kWarpgroupSplitN + epilogue_wg_n_idx;
                            const uint32_t out_n = n_block_idx * L1_OUT_BLOCK_N + wg_l1_out_n_offset;
                            for (uint32_t tok = warp_idx_in_wg; tok < valid_m; tok += 4) {
                                const float w = __ldg(l1_topk_weights_buffer.get_data_buffer(m_idx + tok).get_base_ptr<float>());
                                const float2 v = *reinterpret_cast<const float2*>(wg_fp32 + tok * kSwapFp32Stride + lane_idx * 2);
                                const float vx = v.x * w;
                                const float vy = v.y * w;
                                float amax = fmaxf(fabsf(vx), fabsf(vy));
                                amax = math::warp_reduce<32, false>(amax, math::ReduceMax<float>());
                                float2 sf_pair, sf_inv_pair;
                                sm90_fp8_mega_moe_get_e4m3_sf_and_sf_inv({amax, amax}, sf_pair, sf_inv_pair);
                                if (lane_idx == 0) {
                                    sf_base_ptr[k_sf_idx * kNumPaddedSFPoolTokens + (pool_block_idx * SF_BLOCK_M + tok)] = sf_pair.x;
                                }
                                const __nv_fp8x2_e4m3 pair(make_float2(vx * sf_inv_pair.x, vy * sf_inv_pair.x));
                                auto* dst_fp8 = l2_token_buffer.get_data_buffer(m_idx + tok).get_base_ptr<uint8_t>() + out_n + lane_idx * 2u;
                                *reinterpret_cast<uint16_t*>(dst_fp8) = pair.__x;
                            }
                            asm volatile("fence.acq_rel.gpu;" ::: "memory");
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                            if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                                ptx::red_add_rel(
                                    reinterpret_cast<uint32_t*>(workspace.get_l2_arrival_mask_ptr(pool_block_idx)), 1u);
                            }
                        } else {
                            // Bank-conflict-free coalesced 256-byte/warp NVLink scatter via padded smem_cd_l2
                            constexpr uint32_t kSwapL2Rows = BLOCK_M == 16 ? 16u : (BLOCK_M == 32 ? 32u : 48u);
                            constexpr uint32_t kSwapL2Stride = WG_BLOCK_N + 8u; // 136 BF16 = 272B (16B aligned, 0 bank conflicts!)
                            DG_STATIC_ASSERT(kWarpgroupSplitN * kSwapL2Rows * kSwapL2Stride * sizeof(nv_bfloat16) <= SMEM_CD_SIZE,
                                             "Padded swapAB L2 staging exceeds SMEM_CD_SIZE");
                            nv_bfloat16* wg_l2 = smem_cd_l2 + epilogue_wg_n_idx * kSwapL2Rows * kSwapL2Stride;
                            #pragma unroll
                            for (uint32_t half = 0; half < kSwapWeightHalves; ++half) {
                                #pragma unroll
                                for (uint32_t i = 0; i < kChunks; ++i) {
                                    const uint32_t token_0 = i * 8 + col_idx * 2;
                                    const uint32_t token_1 = token_0 + 1;
                                    if (token_0 < valid_m) {
                                        wg_l2[token_0 * kSwapL2Stride + half * 64 + r_0] = __float2bfloat16_rn(acc[half][i * 4 + 0]);
                                        wg_l2[token_0 * kSwapL2Stride + half * 64 + r_1] = __float2bfloat16_rn(acc[half][i * 4 + 2]);
                                    }
                                    if (token_1 < valid_m) {
                                        wg_l2[token_1 * kSwapL2Stride + half * 64 + r_0] = __float2bfloat16_rn(acc[half][i * 4 + 1]);
                                        wg_l2[token_1 * kSwapL2Stride + half * 64 + r_1] = __float2bfloat16_rn(acc[half][i * 4 + 3]);
                                    }
                                }
                            }
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                            const uint32_t row_in_warp_block = lane_idx / 16u;
                            const uint32_t lane_in_row = lane_idx & 15u;
                            for (uint32_t tok = warp_idx_in_wg * 2u + row_in_warp_block; tok < valid_m; tok += 8u) {
                                const auto packed = *reinterpret_cast<const uint4*>(
                                    wg_l2 + tok * kSwapL2Stride + lane_in_row * 8u);
                                const auto* meta_ptr = workspace.get_token_src_metadata_ptr(m_idx + tok);
                                const uint32_t dst_rank = __ldg(&meta_ptr->rank_idx);
                                const uint32_t dst_tok  = __ldg(&meta_ptr->token_idx);
                                const uint32_t dst_topk = __ldg(&meta_ptr->topk_idx);
                                const auto dst_token = combine_token_buffer.get_rank_buffer(dst_topk)
                                    .get_data_buffer(dst_tok);
                                auto dst_ptr = math::advance_ptr<uint4>(
                                    dst_token.get_base_ptr(),
                                    (n_idx + wg_n_offset) * sizeof(nv_bfloat16) + lane_in_row * sizeof(uint4));
                                *sym_buffer.map(dst_ptr, dst_rank) = packed;
                            }
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                        }
                    };
                    if (valid_m <= 8u)       run_small_swap.template operator()<8>();
                    else if constexpr (BLOCK_M == 16) {
                        run_small_swap.template operator()<16>();
                    } else {
                        if (valid_m <= 16u)      run_small_swap.template operator()<16>();
                        else if (valid_m <= 24u) run_small_swap.template operator()<24>();
                        else if constexpr (BLOCK_M == 32) {
                            run_small_swap.template operator()<32>();
                        } else {
                            if (valid_m <= 32u)      run_small_swap.template operator()<32>();
                            else if (valid_m <= 40u) run_small_swap.template operator()<40>();
                            else                     run_small_swap.template operator()<48>();
                        }
                    }
                } else if constexpr (BLOCK_M == 64) {
                    // valid_m in 49..64: pipelined normal non-swapped WGMMA (zero stalls, zero spills, in-register epilogue!)
                    using Normal64WGMMA = typename mma::sm90::FP8MMASelector<64>::type;
                    constexpr uint32_t kN64 = Normal64WGMMA::kNumAccum;  // 32 floats
                    if constexpr (kPhaseConstL1) {
                        float acc_gate[kN64] = {};
                        float acc_up[kN64] = {};
                        float partial[2][kN64];

                        for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                            full_barriers[stage_idx]->wait(phase);
                            // Issue Gate and Up WGMMA back-to-back into partial[0] and partial[1]
                            #pragma unroll
                            for (uint32_t part = 0; part < 2; ++part) {
                                #pragma unroll
                                for (uint32_t i = 0; i < kN64; ++i) ptx::warpgroup_fence_operand(partial[part][i]);
                                ptx::warpgroup_arrive();
                                const uint32_t b_off = (part * 2 + epilogue_wg_n_idx) * 64 * BLOCK_K;
                                #pragma unroll
                                for (uint32_t k = 0; k < BLOCK_K / Normal64WGMMA::K; ++k) {
                                    const uint32_t off = k * Normal64WGMMA::K;
                                    auto a = mma::sm90::make_smem_desc(smem_a[stage_idx] + off, 1);
                                    auto b = mma::sm90::make_smem_desc(smem_b[stage_idx] + b_off + off, 1);
                                    Normal64WGMMA::wgmma(a, b, partial[part], k);
                                }
                                ptx::warpgroup_commit_batch();
                                #pragma unroll
                                for (uint32_t i = 0; i < kN64; ++i) ptx::warpgroup_fence_operand(partial[part][i]);
                            }
                            const float scale_a_0 = ptx::ld_shared(smem_sfa[stage_idx] + r_0);
                            const float scale_a_1 = ptx::ld_shared(smem_sfa[stage_idx] + r_1);
                            const float gate_sf = __shfl_sync(0xffffffffu, warp_sf0, k_block_idx);
                            const float up_sf   = __shfl_sync(0xffffffffu, warp_sf1, k_block_idx);
                            const float s0_g = scale_a_0 * gate_sf, s1_g = scale_a_1 * gate_sf;
                            const float s0_u = scale_a_0 * up_sf,   s1_u = scale_a_1 * up_sf;

                            ptx::warpgroup_wait<1>();
                            #pragma unroll
                            for (uint32_t i = 0; i < kN64 / 4; ++i) {
                                acc_gate[i * 4 + 0] += s0_g * partial[0][i * 4 + 0];
                                acc_gate[i * 4 + 1] += s0_g * partial[0][i * 4 + 1];
                                acc_gate[i * 4 + 2] += s1_g * partial[0][i * 4 + 2];
                                acc_gate[i * 4 + 3] += s1_g * partial[0][i * 4 + 3];
                            }
                            ptx::warpgroup_wait<0>();
                            if (lane_idx == 0) empty_barriers[stage_idx]->arrive();
                            #pragma unroll
                            for (uint32_t i = 0; i < kN64 / 4; ++i) {
                                acc_up[i * 4 + 0] += s0_u * partial[1][i * 4 + 0];
                                acc_up[i * 4 + 1] += s0_u * partial[1][i * 4 + 1];
                                acc_up[i * 4 + 2] += s1_u * partial[1][i * 4 + 2];
                                acc_up[i * 4 + 3] += s1_u * partial[1][i * 4 + 3];
                            }
                        }

                        // Pure in-register L1 epilogue: SwiGLU * topk_weight -> 4-lane amax -> FP8 -> wg_fp8 -> TMA store!
                        constexpr uint32_t kPairs = kN64 / 4;  // 8 pairs (16 cols/thread x 4 lanes = 64 cols)
                        const float w_r0 = valid_r0 ? *l1_topk_weights_buffer.get_data_buffer(m_idx + r_0).get_base_ptr<float>() : 0.0f;
                        const float w_r1 = valid_r1 ? *l1_topk_weights_buffer.get_data_buffer(m_idx + r_1).get_base_ptr<float>() : 0.0f;
                        float sv_r0[kPairs][2], sv_r1[kPairs][2];
                        float amax_r0 = 0.0f, amax_r1 = 0.0f;
                        #pragma unroll
                        for (uint32_t p = 0; p < kPairs; ++p) {
                            if (valid_r0) {
                                sv_r0[p][0] = sm90_fp8_mega_moe_swiglu<kFastMath, kActivationClamp>(acc_gate[p * 4 + 0], acc_up[p * 4 + 0]) * w_r0;
                                sv_r0[p][1] = sm90_fp8_mega_moe_swiglu<kFastMath, kActivationClamp>(acc_gate[p * 4 + 1], acc_up[p * 4 + 1]) * w_r0;
                                amax_r0 = fmaxf(amax_r0, fmaxf(fabsf(sv_r0[p][0]), fabsf(sv_r0[p][1])));
                            } else { sv_r0[p][0] = 0.0f; sv_r0[p][1] = 0.0f; }
                            if (valid_r1) {
                                sv_r1[p][0] = sm90_fp8_mega_moe_swiglu<kFastMath, kActivationClamp>(acc_gate[p * 4 + 2], acc_up[p * 4 + 2]) * w_r1;
                                sv_r1[p][1] = sm90_fp8_mega_moe_swiglu<kFastMath, kActivationClamp>(acc_gate[p * 4 + 3], acc_up[p * 4 + 3]) * w_r1;
                                amax_r1 = fmaxf(amax_r1, fmaxf(fabsf(sv_r1[p][0]), fabsf(sv_r1[p][1])));
                            } else { sv_r1[p][0] = 0.0f; sv_r1[p][1] = 0.0f; }
                        }
                        amax_r0 = math::warp_reduce<4, false>(amax_r0, math::ReduceMax<float>());
                        amax_r1 = math::warp_reduce<4, false>(amax_r1, math::ReduceMax<float>());
                        float2 sf_pair, sf_inv_pair;
                        sm90_fp8_mega_moe_get_e4m3_sf_and_sf_inv({amax_r0, amax_r1}, sf_pair, sf_inv_pair);
                        if (col_idx == 0) {
                            auto sf_base_ptr = l2_sf_buffer.get_base_ptr<float>();
                            const uint32_t k_sf_idx = n_block_idx * kWarpgroupSplitN + epilogue_wg_n_idx;
                            if (valid_r0) sf_base_ptr[k_sf_idx * kNumPaddedSFPoolTokens + (pool_block_idx * SF_BLOCK_M + r_0)] = sf_pair.x;
                            if (valid_r1) sf_base_ptr[k_sf_idx * kNumPaddedSFPoolTokens + (pool_block_idx * SF_BLOCK_M + r_1)] = sf_pair.y;
                        }
                        cutlass::float_e4m3_t* wg_fp8 = smem_cd_l1 + epilogue_wg_n_idx * BLOCK_M * WG_L1_OUT_BLOCK_N;
                        #pragma unroll
                        for (uint32_t p = 0; p < kPairs; ++p) {
                            const uint32_t col = p * 8 + col_idx * 2;
                            if (valid_r0) {
                                const __nv_fp8x2_e4m3 pr0(make_float2(sv_r0[p][0] * sf_inv_pair.x, sv_r0[p][1] * sf_inv_pair.x));
                                *reinterpret_cast<uint16_t*>(wg_fp8 + r_0 * WG_L1_OUT_BLOCK_N + col) = pr0.__x;
                            }
                            if (valid_r1) {
                                const __nv_fp8x2_e4m3 pr1(make_float2(sv_r1[p][0] * sf_inv_pair.y, sv_r1[p][1] * sf_inv_pair.y));
                                *reinterpret_cast<uint16_t*>(wg_fp8 + r_1 * WG_L1_OUT_BLOCK_N + col) = pr1.__x;
                            }
                        }
                        ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                        if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                            const uint32_t out_n = n_block_idx * L1_OUT_BLOCK_N + wg_l1_out_n_offset;
                            cute::tma_store_fence();
                            cute::SM90_TMA_STORE_2D::copy(&tensor_map_l1_output, wg_fp8, out_n, m_idx);
                            cute::SM90_TMA_STORE_2D::copy(&tensor_map_l1_output, wg_fp8 + 32u * WG_L1_OUT_BLOCK_N, out_n, m_idx + 32u);
                            cute::tma_store_arrive();
                            ptx::tma_store_wait<0>();
                            ptx::red_add_rel(
                                reinterpret_cast<uint32_t*>(workspace.get_l2_arrival_mask_ptr(pool_block_idx)), 1u);
                        }
                        ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                    } else {
                        // Ring-pipelined 2 x m64n64k32 L2 (128 floats total, zero spills, full TC overlap!)
                        float acc[2][kN64] = {};
                        float partial[2][kN64];

                        for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                            full_barriers[stage_idx]->wait(phase);
                            auto issue_n64 = [&](uint32_t slot, uint32_t half, uint32_t grp) {
                                #pragma unroll
                                for (uint32_t i = 0; i < kN64; ++i) ptx::warpgroup_fence_operand(partial[slot][i]);
                                ptx::warpgroup_arrive();
                                #pragma unroll
                                for (uint32_t k = 0; k < (BLOCK_K / 2) / Normal64WGMMA::K; ++k) {
                                    const uint32_t off = grp * (BLOCK_K / 2) + k * Normal64WGMMA::K;
                                    auto a = mma::sm90::make_smem_desc(smem_a[stage_idx] + off, 1);
                                    auto b = mma::sm90::make_smem_desc(
                                        smem_b[stage_idx] + smem_b_wg_offset + half * 64 * BLOCK_K + off, 1);
                                    Normal64WGMMA::wgmma(a, b, partial[slot], k);
                                }
                                ptx::warpgroup_commit_batch();
                                #pragma unroll
                                for (uint32_t i = 0; i < kN64; ++i) ptx::warpgroup_fence_operand(partial[slot][i]);
                            };
                            issue_n64(0, 0, 0);
                            issue_n64(1, 1, 0);
                            const float scale_a_0_lo = ptx::ld_shared(smem_sfa[stage_idx] + r_0);
                            const float scale_a_1_lo = ptx::ld_shared(smem_sfa[stage_idx] + r_1);
                            const float scale_a_0_hi = ptx::ld_shared(smem_sfa[stage_idx] + SFA_TILE_STRIDE + r_0);
                            const float scale_a_1_hi = ptx::ld_shared(smem_sfa[stage_idx] + SFA_TILE_STRIDE + r_1);
                            const float l2_sf = __shfl_sync(0xffffffffu, warp_sf0, k_block_idx);
                            const float s0_lo = scale_a_0_lo * l2_sf, s1_lo = scale_a_1_lo * l2_sf;
                            const float s0_hi = scale_a_0_hi * l2_sf, s1_hi = scale_a_1_hi * l2_sf;

                            auto accum_n64 = [&](uint32_t slot, uint32_t half, float s0, float s1) {
                                #pragma unroll
                                for (uint32_t i = 0; i < kN64 / 4; ++i) {
                                    acc[half][i * 4 + 0] += s0 * partial[slot][i * 4 + 0];
                                    acc[half][i * 4 + 1] += s0 * partial[slot][i * 4 + 1];
                                    acc[half][i * 4 + 2] += s1 * partial[slot][i * 4 + 2];
                                    acc[half][i * 4 + 3] += s1 * partial[slot][i * 4 + 3];
                                }
                            };
                            ptx::warpgroup_wait<1>();
                            accum_n64(0, 0, s0_lo, s1_lo);
                            issue_n64(0, 0, 1);
                            ptx::warpgroup_wait<1>();
                            accum_n64(1, 1, s0_lo, s1_lo);
                            issue_n64(1, 1, 1);
                            ptx::warpgroup_wait<1>();
                            accum_n64(0, 0, s0_hi, s1_hi);
                            ptx::warpgroup_wait<0>();
                            if (lane_idx == 0) empty_barriers[stage_idx]->arrive();
                            accum_n64(1, 1, s0_hi, s1_hi);
                        }

                        // Direct register-to-NVLink st.global.v4.u32 scatter (zero SMEM, zero sync!)
                        uint4* destinations[2];
                        #pragma unroll
                        for (uint32_t row = 0; row < 2; ++row) {
                            const uint32_t token = row == 0 ? r_0 : r_1;
                            if (token < valid_m) {
                                const auto metadata = *workspace.get_token_src_metadata_ptr(m_idx + token);
                                const auto dst_token = combine_token_buffer.get_rank_buffer(metadata.topk_idx)
                                    .get_data_buffer(metadata.token_idx);
                                auto ptr = math::advance_ptr<uint4>(dst_token.get_base_ptr(),
                                    (n_idx + wg_n_offset) * sizeof(nv_bfloat16));
                                destinations[row] = sym_buffer.map(ptr, metadata.rank_idx);
                            }
                        }
                        #pragma unroll
                        for (uint32_t half = 0; half < 2; ++half) {
                            #pragma unroll
                            for (uint32_t i = 0; i < kN64 / 8; ++i) {
                                #pragma unroll
                                for (uint32_t row = 0; row < 2; ++row) {
                                    const uint32_t lo = math::cast_into_bf16_and_pack(
                                        acc[half][i * 8 + row * 2], acc[half][i * 8 + row * 2 + 1]);
                                    const uint32_t hi = math::cast_into_bf16_and_pack(
                                        acc[half][i * 8 + row * 2 + 4], acc[half][i * 8 + row * 2 + 5]);
                                    const uint32_t peer_lo = __shfl_xor_sync(0xffffffff, lo, 1);
                                    const uint32_t peer_hi = __shfl_xor_sync(0xffffffff, hi, 1);
                                    const uint32_t x = (col_idx & 1u) ? peer_hi : lo;
                                    const uint32_t y = (col_idx & 1u) ? hi : peer_lo;
                                    const uint4 packed = make_uint4(x, y,
                                        __shfl_xor_sync(0xffffffff, x, 2),
                                        __shfl_xor_sync(0xffffffff, y, 2));
                                    if ((row == 0 ? valid_r0 : valid_r1) and col_idx < 2) {
                                        auto ptr = destinations[row] + half * 8 + i * 2 + col_idx;
                                        asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                                            :: "l"(ptr), "r"(packed.x), "r"(packed.y), "r"(packed.z), "r"(packed.w)
                                            : "memory");
                                    }
                                }
                            }
                        }
                    }
                }
            } else {

            // ---------------- GEMM ----------------
            using WGMMA = L1WGMMA;
            constexpr uint32_t kAccumPerThread = kSwapABActive ? kSwapAccumPerHalf * kSwapWeightHalves : WGMMA::kNumAccum;
            float final_accum[kAccumPerThread] = {};

            bool handled_math = false;
            if constexpr (kMimo128SF and kFP8SwapAB and not kSwapABActive and BLOCK_M == 64 and kNumEpilogueThreads == 256) {
                if (valid_m <= 48) {
                    auto run_tail = [&]<uint32_t N_SWAP>() {
                        using TailWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                        constexpr uint32_t kTailAccum = TailWGMMA::kNumAccum;
                        float tail_final[2 * kTailAccum] = {};
                        for (uint32_t kb = 0; kb < num_k_blocks; advance_pipeline(kb)) {
                            full_barriers[stage_idx]->wait(phase);
                            float gate_sf, up_sf;
                            if (block_phase == sched::BlockPhase::Linear1) {
                                constexpr uint32_t kSFK = kHidden / 128;
                                constexpr uint32_t kSFGate = kIntermediateHidden / 128;
                                const float* base = l1_weights_sf[local_expert_idx] + kb;
                                gate_sf = __ldg(base + (sf_n_block_idx / 2) * kSFK);
                                up_sf = __ldg(base + (kSFGate + sf_n_block_idx / 2) * kSFK);
                            } else {
                                constexpr uint32_t kSFK = kIntermediateHidden / 128;
                                gate_sf = __ldg(l2_weights_sf[local_expert_idx] + sf_n_block_idx * kSFK + kb);
                                up_sf = gate_sf;
                            }
                            #pragma unroll
                            for (uint32_t half = 0; half < 2; ++half) {
                                float accum[kTailAccum];
                                #pragma unroll
                                for (uint32_t i = 0; i < kTailAccum; ++i)
                                    ptx::warpgroup_fence_operand(accum[i]);
                                ptx::warpgroup_arrive();
                                #pragma unroll
                                for (uint32_t k = 0; k < BLOCK_K / TailWGMMA::K; ++k) {
                                    auto desc_a = mma::sm90::make_smem_desc(smem_b[stage_idx] + smem_b_wg_offset + half * 64 * BLOCK_K + k * TailWGMMA::K, 1);
                                    auto desc_b = mma::sm90::make_smem_desc(smem_a[stage_idx] + k * TailWGMMA::K, 1);
                                    TailWGMMA::wgmma(desc_a, desc_b, accum, k);
                                }
                                ptx::warpgroup_commit_batch();
                                #pragma unroll
                                for (uint32_t i = 0; i < kTailAccum; ++i)
                                    ptx::warpgroup_fence_operand(accum[i]);
                                ptx::warpgroup_wait<0>();
                                #pragma unroll
                                for (uint32_t i = 0; i < kTailAccum / 4; ++i) {
                                    const uint32_t t0 = i * 8 + col_idx * 2;
                                    const uint32_t t1 = t0 + 1;
                                    const float s0 = t0 < valid_m ? ptx::ld_shared(smem_sfa[stage_idx] + t0) : 0.0f;
                                    const float s1 = t1 < valid_m ? ptx::ld_shared(smem_sfa[stage_idx] + t1) : 0.0f;
                                    tail_final[half * kTailAccum + i * 4 + 0] += s0 * gate_sf * accum[i * 4 + 0];
                                    tail_final[half * kTailAccum + i * 4 + 1] += s1 * gate_sf * accum[i * 4 + 1];
                                    tail_final[half * kTailAccum + i * 4 + 2] += s0 * up_sf * accum[i * 4 + 2];
                                    tail_final[half * kTailAccum + i * 4 + 3] += s1 * up_sf * accum[i * 4 + 3];
                                }
                            }
                            if (lane_idx == 0)
                                empty_barriers[stage_idx]->arrive();
                        }
                        // Wider tails transpose in 32-row chunks to retain the
                        // existing scratch allocation and FP32 epilogue input.
                        static_assert(32 * BLOCK_N * sizeof(float) <= SMEM_CD_SIZE);
                        auto scratch = reinterpret_cast<float*>(smem_cd_l1);
                        #pragma unroll
                        for (uint32_t chunk = 0; chunk < (N_SWAP + 31) / 32; ++chunk) {
                            #pragma unroll
                            for (uint32_t half = 0; half < 2; ++half) {
                                #pragma unroll
                                for (uint32_t i = chunk * 4; i < cute::min((chunk + 1) * 4, kTailAccum / 4); ++i) {
                                    const uint32_t t0 = i * 8 + col_idx * 2;
                                    const uint32_t t1 = t0 + 1;
                                    const uint32_t n0 = wg_n_offset + half * 64 + r_0;
                                    const uint32_t n1 = n0 + 8;
                                    if (t0 < valid_m) {
                                        scratch[(t0 % 32) * BLOCK_N + n0] = tail_final[half * kTailAccum + i * 4 + 0];
                                        scratch[(t0 % 32) * BLOCK_N + n1] = tail_final[half * kTailAccum + i * 4 + 2];
                                    }
                                    if (t1 < valid_m) {
                                        scratch[(t1 % 32) * BLOCK_N + n0] = tail_final[half * kTailAccum + i * 4 + 1];
                                        scratch[(t1 % 32) * BLOCK_N + n1] = tail_final[half * kTailAccum + i * 4 + 3];
                                    }
                                }
                            }
                            ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread / 4; ++i) {
                                const uint32_t n = wg_n_offset + i * 8 + col_idx * 2;
                                if (valid_r0 and row_offset_r0 / 32 == chunk) {
                                    final_accum[i * 4 + 0] = scratch[(row_offset_r0 % 32) * BLOCK_N + n];
                                    final_accum[i * 4 + 1] = scratch[(row_offset_r0 % 32) * BLOCK_N + n + 1];
                                }
                                if (valid_r1 and row_offset_r1 / 32 == chunk) {
                                    final_accum[i * 4 + 2] = scratch[(row_offset_r1 % 32) * BLOCK_N + n];
                                    final_accum[i * 4 + 3] = scratch[(row_offset_r1 % 32) * BLOCK_N + n + 1];
                                }
                            }
                            ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                        }
                    };
                    if (valid_m <= 8) run_tail.template operator()<8>();
                    else if (valid_m <= 16) run_tail.template operator()<16>();
                    else if (valid_m <= 24) run_tail.template operator()<24>();
                    else if (valid_m <= 32) run_tail.template operator()<32>();
                    else if (valid_m <= 40) run_tail.template operator()<40>();
                    else run_tail.template operator()<48>();
                    handled_math = true;
                }
            }
            // Small decode tiles overlap scale promotion with a second WGMMA
            // group. Two warpgroups consume both weight halves before releasing
            // the stage; four warpgroups pair consecutive stages. M64 uses one bank.
            if constexpr (kMimo128SF and kSwapABActive and BLOCK_M <= 64) {
                auto run_decode = [&]<uint32_t N_SWAP, bool kL1>() {
                    using DecodeWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                    constexpr uint32_t kDecodeAccum = DecodeWGMMA::kNumAccum;
                    auto issue = [&](uint32_t stage, uint32_t half, float* accum) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kDecodeAccum; ++i)
                            ptx::warpgroup_fence_operand(accum[i]);
                        ptx::warpgroup_arrive();
                        #pragma unroll
                        for (uint32_t k = 0; k < BLOCK_K / DecodeWGMMA::K; ++k) {
                            auto desc_a = mma::sm90::make_smem_desc(smem_b[stage] + smem_b_wg_offset + half * 64 * BLOCK_K + k * DecodeWGMMA::K, 1);
                            auto desc_b = mma::sm90::make_smem_desc(smem_a[stage] + k * DecodeWGMMA::K, 1);
                            DecodeWGMMA::wgmma(desc_a, desc_b, accum, k);
                        }
                        ptx::warpgroup_commit_batch();
                        #pragma unroll
                        for (uint32_t i = 0; i < kDecodeAccum; ++i)
                            ptx::warpgroup_fence_operand(accum[i]);
                    };
                    auto promote = [&](uint32_t stage, uint32_t kb, uint32_t half, const float* accum) {
                        float gate_sf, up_sf;
                        if constexpr (kL1) {
                            constexpr uint32_t kSFK = kHidden / 128;
                            constexpr uint32_t kSFGate = kIntermediateHidden / 128;
                            const float* base = l1_weights_sf[local_expert_idx] + kb;
                            gate_sf = __ldg(base + (sf_n_block_idx / 2) * kSFK);
                            up_sf = __ldg(base + (kSFGate + sf_n_block_idx / 2) * kSFK);
                        } else {
                            constexpr uint32_t kSFK = kIntermediateHidden / 128;
                            gate_sf = __ldg(l2_weights_sf[local_expert_idx] + sf_n_block_idx * kSFK + kb);
                            up_sf = gate_sf;
                        }
                        #pragma unroll
                        for (uint32_t i = 0; i < kDecodeAccum / 4; ++i) {
                            const uint32_t t0 = i * 8 + col_idx * 2;
                            const uint32_t t1 = t0 + 1;
                            const float s0 = t0 < valid_m ? ptx::ld_shared(smem_sfa[stage] + t0) : 0.0f;
                            const float s1 = t1 < valid_m ? ptx::ld_shared(smem_sfa[stage] + t1) : 0.0f;
                            final_accum[half * kSwapAccumPerHalf + i * 4 + 0] += s0 * gate_sf * accum[i * 4 + 0];
                            final_accum[half * kSwapAccumPerHalf + i * 4 + 1] += s1 * gate_sf * accum[i * 4 + 1];
                            final_accum[half * kSwapAccumPerHalf + i * 4 + 2] += s0 * up_sf * accum[i * 4 + 2];
                            final_accum[half * kSwapAccumPerHalf + i * 4 + 3] += s1 * up_sf * accum[i * 4 + 3];
                        }
                        if (lane_idx == 0 and kSwapWeightHalves == 1) empty_barriers[stage]->arrive();
                    };
                    if constexpr (kSwapWeightHalves == 2) {
                        for (uint32_t kb = 0; kb < num_k_blocks; advance_pipeline(kb)) {
                            float first[kDecodeAccum], second[kDecodeAccum], scales[kDecodeAccum];
                            full_barriers[stage_idx]->wait(phase);
                            issue(stage_idx, 0, first);
                            issue(stage_idx, 1, second);
                            float gate_sf, up_sf;
                            if constexpr (kStageWeightSF) {
                                const float2 weight_sf = ptx::ld_shared(
                                    reinterpret_cast<const float2*>(smem_sfa[stage_idx] + SFA_TILE_STRIDE));
                                gate_sf = kL1 or sf_n_block_idx % 2 == 0 ? weight_sf.x : weight_sf.y;
                                up_sf = kL1 ? weight_sf.y : gate_sf;
                            } else if constexpr (kL1) {
                                constexpr uint32_t kSFK = kHidden / 128;
                                constexpr uint32_t kSFGate = kIntermediateHidden / 128;
                                const float* base = l1_weights_sf[local_expert_idx] + kb;
                                gate_sf = __ldg(base + (sf_n_block_idx / 2) * kSFK);
                                up_sf = __ldg(base + (kSFGate + sf_n_block_idx / 2) * kSFK);
                            } else {
                                constexpr uint32_t kSFK = kIntermediateHidden / 128;
                                gate_sf = __ldg(l2_weights_sf[local_expert_idx] + sf_n_block_idx * kSFK + kb);
                                up_sf = gate_sf;
                            }
                            #pragma unroll
                            for (uint32_t i = 0; i < kDecodeAccum / 4; ++i) {
                                const uint32_t t0 = i * 8 + col_idx * 2;
                                const uint32_t t1 = t0 + 1;
                                const float2 sf = ptx::ld_shared(
                                    reinterpret_cast<const float2*>(smem_sfa[stage_idx] + t0));
                                const float s0 = t0 < valid_m ? sf.x : 0.0f;
                                const float s1 = t1 < valid_m ? sf.y : 0.0f;
                                scales[i * 4 + 0] = s0 * gate_sf;
                                scales[i * 4 + 1] = s1 * gate_sf;
                                scales[i * 4 + 2] = s0 * up_sf;
                                scales[i * 4 + 3] = s1 * up_sf;
                            }
                            ptx::warpgroup_wait<1>();
                            #pragma unroll
                            for (uint32_t i = 0; i < kDecodeAccum; ++i)
                                final_accum[i] += scales[i] * first[i];
                            ptx::warpgroup_wait<0>();
                            #pragma unroll
                            for (uint32_t i = 0; i < kDecodeAccum; ++i)
                                final_accum[kSwapAccumPerHalf + i] += scales[i] * second[i];
                            if (kStageWeightSF or lane_idx == 0) empty_barriers[stage_idx]->arrive();
                        }
                    } else if constexpr (BLOCK_M == 64) {
                        for (uint32_t kb = 0; kb < num_k_blocks; advance_pipeline(kb)) {
                            float accum[kDecodeAccum];
                            full_barriers[stage_idx]->wait(phase);
                            issue(stage_idx, 0, accum);
                            ptx::warpgroup_wait<0>();
                            promote(stage_idx, kb, 0, accum);
                        }
                    } else {
                        for (uint32_t kb = 0; kb < num_k_blocks;) {
                            float even[kDecodeAccum], odd[kDecodeAccum];
                            const uint32_t even_stage = stage_idx;
                            full_barriers[stage_idx]->wait(phase);
                            issue(even_stage, 0, even);
                            advance_pipeline(kb);
                            const uint32_t odd_stage = stage_idx;
                            full_barriers[stage_idx]->wait(phase);
                            issue(odd_stage, 0, odd);
                            advance_pipeline(kb);
                            ptx::warpgroup_wait<1>();
                            promote(even_stage, kb - 2, 0, even);
                            ptx::warpgroup_wait<0>();
                            promote(odd_stage, kb - 1, 0, odd);
                        }
                    }
                };
                if (block_phase == sched::BlockPhase::Linear1) {
                    if (valid_m <= 8) run_decode.template operator()<8, true>();
                    else if (valid_m <= 16) run_decode.template operator()<16, true>();
                    else if constexpr (BLOCK_M == 64) {
                        if (valid_m <= 24) run_decode.template operator()<24, true>();
                        else if (valid_m <= 32) run_decode.template operator()<32, true>();
                        else if (valid_m <= 40) run_decode.template operator()<40, true>();
                        else if (valid_m <= 48) run_decode.template operator()<48, true>();
                        else if (valid_m <= 56) run_decode.template operator()<56, true>();
                        else run_decode.template operator()<64, true>();
                    } else if constexpr (BLOCK_M >= 32) {
                        if (valid_m <= 24) run_decode.template operator()<24, true>();
                        else run_decode.template operator()<32, true>();
                    }
                } else {
                    if (valid_m <= 8) run_decode.template operator()<8, false>();
                    else if (valid_m <= 16) run_decode.template operator()<16, false>();
                    else if constexpr (BLOCK_M == 64) {
                        if (valid_m <= 24) run_decode.template operator()<24, false>();
                        else if (valid_m <= 32) run_decode.template operator()<32, false>();
                        else if (valid_m <= 40) run_decode.template operator()<40, false>();
                        else if (valid_m <= 48) run_decode.template operator()<48, false>();
                        else if (valid_m <= 56) run_decode.template operator()<56, false>();
                        else run_decode.template operator()<64, false>();
                    } else if constexpr (BLOCK_M >= 32) {
                        if (valid_m <= 24) run_decode.template operator()<24, false>();
                        else run_decode.template operator()<32, false>();
                    }
                }
                handled_math = true;
            }
            if constexpr (kReuseAccumAsFinal) {
                auto prescale_l1_final = [&](const float& scale_a_0, const float& scale_a_1,
                                             const float& gate_sf, const float& up_sf) {
                    const float inv_s0_gate = kFastMath ? math::fast_rcp(scale_a_0 * gate_sf) : 1.0f / (scale_a_0 * gate_sf);
                    const float inv_s1_gate = kFastMath ? math::fast_rcp(scale_a_1 * gate_sf) : 1.0f / (scale_a_1 * gate_sf);
                    const float inv_s0_up = kFastMath ? math::fast_rcp(scale_a_0 * up_sf) : 1.0f / (scale_a_0 * up_sf);
                    const float inv_s1_up = kFastMath ? math::fast_rcp(scale_a_1 * up_sf) : 1.0f / (scale_a_1 * up_sf);
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                        const float inv_s0 = (i & 1u) ? inv_s0_up : inv_s0_gate;
                        const float inv_s1 = (i & 1u) ? inv_s1_up : inv_s1_gate;
                        final_accum[i*4+0] *= inv_s0;
                        final_accum[i*4+1] *= inv_s0;
                        final_accum[i*4+2] *= inv_s1;
                        final_accum[i*4+3] *= inv_s1;
                    }
                };
                auto postscale_l1_final = [&](const float& scale_a_0, const float& scale_a_1,
                                              const float& gate_sf, const float& up_sf) {
                    const float s0_gate = scale_a_0 * gate_sf;
                    const float s1_gate = scale_a_1 * gate_sf;
                    const float s0_up = scale_a_0 * up_sf;
                    const float s1_up = scale_a_1 * up_sf;
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                        const float s0 = (i & 1u) ? s0_up : s0_gate;
                        const float s1 = (i & 1u) ? s1_up : s1_gate;
                        final_accum[i*4+0] *= s0;
                        final_accum[i*4+1] *= s0;
                        final_accum[i*4+2] *= s1;
                        final_accum[i*4+3] *= s1;
                    }
                };
                auto prescale_l2_final = [&](const float& scale_a_0, const float& scale_a_1,
                                             const float& l2_sf) {
                    const float inv_s0 = kFastMath ? math::fast_rcp(scale_a_0 * l2_sf) : 1.0f / (scale_a_0 * l2_sf);
                    const float inv_s1 = kFastMath ? math::fast_rcp(scale_a_1 * l2_sf) : 1.0f / (scale_a_1 * l2_sf);
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                        final_accum[i*4+0] *= inv_s0;
                        final_accum[i*4+1] *= inv_s0;
                        final_accum[i*4+2] *= inv_s1;
                        final_accum[i*4+3] *= inv_s1;
                    }
                };
                auto postscale_l2_final = [&](const float& scale_a_0, const float& scale_a_1,
                                              const float& l2_sf) {
                    const float s0 = scale_a_0 * l2_sf;
                    const float s1 = scale_a_1 * l2_sf;
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                        final_accum[i*4+0] *= s0;
                        final_accum[i*4+1] *= s0;
                        final_accum[i*4+2] *= s1;
                        final_accum[i*4+3] *= s1;
                    }
                };
                auto rescale_l1_final = [&](const float& prev_scale_a_0, const float& prev_scale_a_1,
                                            const float& prev_gate_sf, const float& prev_up_sf,
                                            const float& scale_a_0, const float& scale_a_1,
                                            const float& gate_sf, const float& up_sf) {
                    const float r0_gate = (prev_scale_a_0 * prev_gate_sf) *
                        (kFastMath ? math::fast_rcp(scale_a_0 * gate_sf) : 1.0f / (scale_a_0 * gate_sf));
                    const float r1_gate = (prev_scale_a_1 * prev_gate_sf) *
                        (kFastMath ? math::fast_rcp(scale_a_1 * gate_sf) : 1.0f / (scale_a_1 * gate_sf));
                    const float r0_up = (prev_scale_a_0 * prev_up_sf) *
                        (kFastMath ? math::fast_rcp(scale_a_0 * up_sf) : 1.0f / (scale_a_0 * up_sf));
                    const float r1_up = (prev_scale_a_1 * prev_up_sf) *
                        (kFastMath ? math::fast_rcp(scale_a_1 * up_sf) : 1.0f / (scale_a_1 * up_sf));
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                        const float r0 = (i & 1u) ? r0_up : r0_gate;
                        const float r1 = (i & 1u) ? r1_up : r1_gate;
                        final_accum[i*4+0] *= r0;
                        final_accum[i*4+1] *= r0;
                        final_accum[i*4+2] *= r1;
                        final_accum[i*4+3] *= r1;
                    }
                };
                auto rescale_l2_final = [&](const float& prev_scale_a_0, const float& prev_scale_a_1,
                                            const float& prev_l2_sf,
                                            const float& scale_a_0, const float& scale_a_1,
                                            const float& l2_sf) {
                    const float r0 = (prev_scale_a_0 * prev_l2_sf) *
                        (kFastMath ? math::fast_rcp(scale_a_0 * l2_sf) : 1.0f / (scale_a_0 * l2_sf));
                    const float r1 = (prev_scale_a_1 * prev_l2_sf) *
                        (kFastMath ? math::fast_rcp(scale_a_1 * l2_sf) : 1.0f / (scale_a_1 * l2_sf));
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                        final_accum[i*4+0] *= r0;
                        final_accum[i*4+1] *= r0;
                        final_accum[i*4+2] *= r1;
                        final_accum[i*4+3] *= r1;
                    }
                };
                auto rescale_l2_act_final = [&](const float& prev_scale_a_0, const float& prev_scale_a_1,
                                                const float& scale_a_0, const float& scale_a_1) {
                    const float r0 = prev_scale_a_0 * (kFastMath ? math::fast_rcp(scale_a_0) : 1.0f / scale_a_0);
                    const float r1 = prev_scale_a_1 * (kFastMath ? math::fast_rcp(scale_a_1) : 1.0f / scale_a_1);
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                        final_accum[i*4+0] *= r0;
                        final_accum[i*4+1] *= r0;
                        final_accum[i*4+2] *= r1;
                        final_accum[i*4+3] *= r1;
                    }
                };

                if constexpr (kHidden >= 7168) {
                    float prev_scale_a_0 = 1.0f, prev_scale_a_1 = 1.0f;
                    float prev_gate_sf = 1.0f, prev_up_sf = 1.0f, prev_l2_sf = 1.0f;
                    for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                        full_barriers[stage_idx]->wait(phase);

                        float scale_a_0_lo, scale_a_1_lo;
                        float scale_a_0_hi, scale_a_1_hi;
                        if (block_phase == sched::BlockPhase::Linear1) {
                            scale_a_0_lo = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r0);
                            scale_a_1_lo = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r1);
                        } else {
                            scale_a_0_lo = ptx::ld_shared(smem_sfa[stage_idx] + 0 * BLOCK_M + row_offset_r0);
                            scale_a_1_lo = ptx::ld_shared(smem_sfa[stage_idx] + 0 * BLOCK_M + row_offset_r1);
                            scale_a_0_hi = ptx::ld_shared(smem_sfa[stage_idx] + 1 * SFA_TILE_STRIDE + row_offset_r0);
                            scale_a_1_hi = ptx::ld_shared(smem_sfa[stage_idx] + 1 * SFA_TILE_STRIDE + row_offset_r1);
                        }

                        constexpr uint32_t kL1SFKBlocks   = kHidden / 128;
                        constexpr uint32_t kL2SFKBlocks   = kIntermediateHidden / 128;
                        constexpr uint32_t kL1SFGateBlks  = kIntermediateHidden / 128;
                        constexpr uint32_t kL1SFPerExpert = (kIntermediateHidden * 2 / 128) * kL1SFKBlocks;
                        constexpr uint32_t kL2SFPerExpert = (kHidden / 128) * kL2SFKBlocks;
                        float gate_sf = 0.0f, up_sf = 0.0f, l2_sf = 0.0f;
                        if (block_phase == sched::BlockPhase::Linear1) {
                            const uint32_t gate_n = sf_n_block_idx / 2u;
                            const uint32_t up_n   = kL1SFGateBlks + gate_n;
                            const float* base = l1_weights_sf[local_expert_idx] + k_block_idx;
                            gate_sf = __ldg(base + gate_n * kL1SFKBlocks);
                            up_sf   = __ldg(base + up_n   * kL1SFKBlocks);
                        } else {
                            l2_sf = __ldg(l2_weights_sf[local_expert_idx]
                                                        + sf_n_block_idx * kL2SFKBlocks + k_block_idx);
                        }

                        if (block_phase == sched::BlockPhase::Linear1) {
                            if (k_block_idx != 0)
                                rescale_l1_final(prev_scale_a_0, prev_scale_a_1,
                                                 prev_gate_sf, prev_up_sf,
                                                 scale_a_0_lo, scale_a_1_lo,
                                                 gate_sf, up_sf);

                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(final_accum[i]);
                            ptx::warpgroup_arrive();
                            #pragma unroll
                            for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++ k) {
                                auto desc_a = mma::sm90::make_smem_desc(
                                    smem_a[stage_idx] + smem_a_wg_offset + k * WGMMA::K, 1);
                                auto desc_b = mma::sm90::make_smem_desc(
                                    smem_b[stage_idx] + smem_b_wg_offset + k * WGMMA::K, 1);
                                WGMMA::wgmma(desc_a, desc_b, final_accum, true);
                            }
                            ptx::warpgroup_commit_batch();
                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(final_accum[i]);
                            ptx::warpgroup_wait<0>();

                            if (lane_idx == 0)
                                empty_barriers[stage_idx]->arrive();

                            prev_scale_a_0 = scale_a_0_lo;
                            prev_scale_a_1 = scale_a_1_lo;
                            prev_gate_sf = gate_sf;
                            prev_up_sf = up_sf;
                        } else {
                            if (k_block_idx != 0)
                                rescale_l2_final(prev_scale_a_0, prev_scale_a_1, prev_l2_sf,
                                                 scale_a_0_lo, scale_a_1_lo, l2_sf);

                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(final_accum[i]);
                            ptx::warpgroup_arrive();
                            #pragma unroll
                            for (uint32_t k = 0; k < (BLOCK_K / 2) / WGMMA::K; ++ k) {
                                auto desc_a = mma::sm90::make_smem_desc(
                                    smem_a[stage_idx] + smem_a_wg_offset + k * WGMMA::K, 1);
                                auto desc_b = mma::sm90::make_smem_desc(
                                    smem_b[stage_idx] + smem_b_wg_offset + k * WGMMA::K, 1);
                                WGMMA::wgmma(desc_a, desc_b, final_accum, true);
                            }
                            ptx::warpgroup_commit_batch();
                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(final_accum[i]);
                            ptx::warpgroup_wait<0>();

                            rescale_l2_act_final(scale_a_0_lo, scale_a_1_lo,
                                                 scale_a_0_hi, scale_a_1_hi);

                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(final_accum[i]);
                            ptx::warpgroup_arrive();
                            #pragma unroll
                            for (uint32_t k = 0; k < (BLOCK_K / 2) / WGMMA::K; ++ k) {
                                const uint32_t k_off = (BLOCK_K / 2) + k * WGMMA::K;
                                auto desc_a = mma::sm90::make_smem_desc(
                                    smem_a[stage_idx] + smem_a_wg_offset + k_off, 1);
                                auto desc_b = mma::sm90::make_smem_desc(
                                    smem_b[stage_idx] + smem_b_wg_offset + k_off, 1);
                                WGMMA::wgmma(desc_a, desc_b, final_accum, true);
                            }
                            ptx::warpgroup_commit_batch();
                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(final_accum[i]);
                            ptx::warpgroup_wait<0>();

                            if (lane_idx == 0)
                                empty_barriers[stage_idx]->arrive();

                            prev_scale_a_0 = scale_a_0_hi;
                            prev_scale_a_1 = scale_a_1_hi;
                            prev_l2_sf = l2_sf;
                        }
                    }

                    if (num_k_blocks != 0) {
                        if (block_phase == sched::BlockPhase::Linear1) {
                            postscale_l1_final(prev_scale_a_0, prev_scale_a_1,
                                               prev_gate_sf, prev_up_sf);
                        } else {
                            postscale_l2_final(prev_scale_a_0, prev_scale_a_1, prev_l2_sf);
                        }
                    }
                } else {
                    for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                        full_barriers[stage_idx]->wait(phase);

                        float scale_a_0_lo, scale_a_1_lo;
                        float scale_a_0_hi, scale_a_1_hi;
                        if (block_phase == sched::BlockPhase::Linear1) {
                            scale_a_0_lo = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r0);
                            scale_a_1_lo = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r1);
                        } else {
                            scale_a_0_lo = ptx::ld_shared(smem_sfa[stage_idx] + 0 * BLOCK_M + row_offset_r0);
                            scale_a_1_lo = ptx::ld_shared(smem_sfa[stage_idx] + 0 * BLOCK_M + row_offset_r1);
                            scale_a_0_hi = ptx::ld_shared(smem_sfa[stage_idx] + 1 * SFA_TILE_STRIDE + row_offset_r0);
                            scale_a_1_hi = ptx::ld_shared(smem_sfa[stage_idx] + 1 * SFA_TILE_STRIDE + row_offset_r1);
                        }

                        constexpr uint32_t kL1SFKBlocks   = kHidden / 128;
                        constexpr uint32_t kL2SFKBlocks   = kIntermediateHidden / 128;
                        constexpr uint32_t kL1SFGateBlks  = kIntermediateHidden / 128;
                        constexpr uint32_t kL1SFPerExpert = (kIntermediateHidden * 2 / 128) * kL1SFKBlocks;
                        constexpr uint32_t kL2SFPerExpert = (kHidden / 128) * kL2SFKBlocks;
                        float gate_sf = 0.0f, up_sf = 0.0f, l2_sf = 0.0f;
                        if (block_phase == sched::BlockPhase::Linear1) {
                            const uint32_t gate_n = sf_n_block_idx / 2u;
                            const uint32_t up_n   = kL1SFGateBlks + gate_n;
                            const float* base = l1_weights_sf[local_expert_idx] + k_block_idx;
                            gate_sf = __ldg(base + gate_n * kL1SFKBlocks);
                            up_sf   = __ldg(base + up_n   * kL1SFKBlocks);
                        } else {
                            l2_sf = __ldg(l2_weights_sf[local_expert_idx]
                                                        + sf_n_block_idx * kL2SFKBlocks + k_block_idx);
                        }

                        if (block_phase == sched::BlockPhase::Linear1) {
                            if (k_block_idx != 0)
                                prescale_l1_final(scale_a_0_lo, scale_a_1_lo, gate_sf, up_sf);

                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(final_accum[i]);
                            ptx::warpgroup_arrive();
                            #pragma unroll
                            for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++ k) {
                                auto desc_a = mma::sm90::make_smem_desc(
                                    smem_a[stage_idx] + smem_a_wg_offset + k * WGMMA::K, 1);
                                auto desc_b = mma::sm90::make_smem_desc(
                                    smem_b[stage_idx] + smem_b_wg_offset + k * WGMMA::K, 1);
                                WGMMA::wgmma(desc_a, desc_b, final_accum, true);
                            }
                            ptx::warpgroup_commit_batch();
                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(final_accum[i]);
                            ptx::warpgroup_wait<0>();

                            if (lane_idx == 0)
                                empty_barriers[stage_idx]->arrive();

                            postscale_l1_final(scale_a_0_lo, scale_a_1_lo, gate_sf, up_sf);
                        } else {
                            if (k_block_idx != 0)
                                prescale_l2_final(scale_a_0_lo, scale_a_1_lo, l2_sf);

                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(final_accum[i]);
                            ptx::warpgroup_arrive();
                            #pragma unroll
                            for (uint32_t k = 0; k < (kMimo128SF ? BLOCK_K : BLOCK_K / 2) / WGMMA::K; ++ k) {
                                auto desc_a = mma::sm90::make_smem_desc(
                                    smem_a[stage_idx] + smem_a_wg_offset + k * WGMMA::K, 1);
                                auto desc_b = mma::sm90::make_smem_desc(
                                    smem_b[stage_idx] + smem_b_wg_offset + k * WGMMA::K, 1);
                                WGMMA::wgmma(desc_a, desc_b, final_accum, true);
                            }
                            ptx::warpgroup_commit_batch();
                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(final_accum[i]);
                            ptx::warpgroup_wait<0>();

                            if constexpr (not kMimo128SF) {
                                postscale_l2_final(scale_a_0_lo, scale_a_1_lo, l2_sf);
                                prescale_l2_final(scale_a_0_hi, scale_a_1_hi, l2_sf);

                                #pragma unroll
                                for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(final_accum[i]);
                                ptx::warpgroup_arrive();
                                #pragma unroll
                                for (uint32_t k = 0; k < (BLOCK_K / 2) / WGMMA::K; ++ k) {
                                    const uint32_t k_off = (BLOCK_K / 2) + k * WGMMA::K;
                                    auto desc_a = mma::sm90::make_smem_desc(
                                        smem_a[stage_idx] + smem_a_wg_offset + k_off, 1);
                                    auto desc_b = mma::sm90::make_smem_desc(
                                        smem_b[stage_idx] + smem_b_wg_offset + k_off, 1);
                                    WGMMA::wgmma(desc_a, desc_b, final_accum, true);
                                }
                                ptx::warpgroup_commit_batch();
                                #pragma unroll
                                for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(final_accum[i]);
                                ptx::warpgroup_wait<0>();

                            }

                            if (lane_idx == 0)
                                empty_barriers[stage_idx]->arrive();

                            postscale_l2_final(scale_a_0_hi, scale_a_1_hi, l2_sf);
                        }
                    }
                }
            } else if (not handled_math) {
                float accum[kAccumPerThread];

                // One coalesced, read-only SF fetch per warp and matrix tile.
                // Each lane owns one K block; shuffles preserve the original
                // FP32 scale bits and the arithmetic/accumulation sequence.
                constexpr bool kWarpWeightSF = kSwapABActive and not kMimo128SF and
                    kHidden == 4096 and kIntermediateHidden == 2048 and BLOCK_K == 128;
                float warp_gate_sf = 0.0f, warp_up_sf = 0.0f;
                if constexpr (kWarpWeightSF) {
                    if (block_phase == sched::BlockPhase::Linear1) {
                        constexpr uint32_t sfk = kHidden / 128;
                        constexpr uint32_t gate_groups = kIntermediateHidden / 128;
                        const float* base = l1_weights_sf[local_expert_idx] + lane_idx;
                        warp_gate_sf = __ldg(base + (sf_n_block_idx / 2u) * sfk);
                        warp_up_sf = __ldg(base + (gate_groups + sf_n_block_idx / 2u) * sfk);
                    } else if (lane_idx < kIntermediateHidden / 128) {
                        warp_gate_sf = __ldg(l2_weights_sf[local_expert_idx] +
                            sf_n_block_idx * (kIntermediateHidden / 128) + lane_idx);
                    }
                }

                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                    full_barriers[stage_idx]->wait(phase);

                    // Read SF (must precede warpgroup_arrive)
                    float scale_a_0_lo, scale_a_1_lo;
                    float scale_a_0_hi, scale_a_1_hi;  // Only used in L2 (per-64 K)
                    if (block_phase == sched::BlockPhase::Linear1) {
                        scale_a_0_lo = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r0);
                        scale_a_1_lo = ptx::ld_shared(smem_sfa[stage_idx] + row_offset_r1);
                    } else {
                        // L2: SFA layout is (K=2, M=BLOCK_M) MN-major; first half SF at offset 0, second at BLOCK_M
                        scale_a_0_lo = ptx::ld_shared(smem_sfa[stage_idx] + 0 * BLOCK_M + row_offset_r0);
                        scale_a_1_lo = ptx::ld_shared(smem_sfa[stage_idx] + 0 * BLOCK_M + row_offset_r1);
                        scale_a_0_hi = ptx::ld_shared(smem_sfa[stage_idx] + 1 * SFA_TILE_STRIDE + row_offset_r0);
                        scale_a_1_hi = ptx::ld_shared(smem_sfa[stage_idx] + 1 * SFA_TILE_STRIDE + row_offset_r1);
                    }

                    // ----- Block (128, 128) weight SF (loaded directly from global) -----
                    // L1 weight SF shape: (E, 2*IH/128, H/128) MN-major. The N axis is
                    // [gate(IH/128), up(IH/128)]; with the gate/up gran-8 interleave on
                    // the FP8 weight, each logical 128-wide N tile covers 64 rows of gate
                    // plus 64 rows of up taken from the same original 128-row block, so:
                    //     gate_sf_n = sf_n_block_idx / 2
                    //     up_sf_n   = (IH/128) + sf_n_block_idx / 2
                    //
                    // L2 weight SF shape: (E, H/128, IH/128) MN-major. One scalar per
                    // logical 128x128 weight-SF tile, broadcast across the matching
                    // WGMMA accumulators.
                    //
                    // Load the weight scale after the barrier from all WG threads.
                    // This keeps scale loads close to their WGMMA use and lets the
                    // read-only cache coalesce the same-address accesses.
                    constexpr uint32_t kL1SFKBlocks   = kHidden / 128;
                    constexpr uint32_t kL2SFKBlocks   = kIntermediateHidden / 128;
                    constexpr uint32_t kL1SFGateBlks  = kIntermediateHidden / 128;
                    constexpr uint32_t kL1SFPerExpert = (kIntermediateHidden * 2 / 128) * kL1SFKBlocks;
                    constexpr uint32_t kL2SFPerExpert = (kHidden / 128) * kL2SFKBlocks;
                    float gate_sf = 0.0f, up_sf = 0.0f, l2_sf = 0.0f;
                    if constexpr (kWarpWeightSF) {
                        const float first = __shfl_sync(0xffffffffu, warp_gate_sf, k_block_idx);
                        if (block_phase == sched::BlockPhase::Linear1) {
                            gate_sf = first;
                            up_sf = __shfl_sync(0xffffffffu, warp_up_sf, k_block_idx);
                        } else {
                            l2_sf = first;
                        }
                    } else if (block_phase == sched::BlockPhase::Linear1) {
                        const uint32_t gate_n = sf_n_block_idx / 2u;
                        const uint32_t up_n   = kL1SFGateBlks + gate_n;
                        const float* base = l1_weights_sf[local_expert_idx] + k_block_idx;
                        gate_sf = __ldg(base + gate_n * kL1SFKBlocks);
                        up_sf   = __ldg(base + up_n   * kL1SFKBlocks);
                    } else {
                        l2_sf = __ldg(l2_weights_sf[local_expert_idx]
                                                    + sf_n_block_idx * kL2SFKBlocks + k_block_idx);
                    }

                    // Keep each K64/K128 dot product and FP32 accumulation order
                    // unchanged, but issue independent weight/scale groups together.
                    // Prepare scales while WGMMA runs, then consume groups in order;
                    // the stage is released only after every reader has completed.
                    auto run_swap_ab = [&]<uint32_t N_SWAP, bool kL1>() {
                        using SwapWGMMA = typename mma::sm90::FP8MMASelector<N_SWAP>::type;
                        constexpr uint32_t count = SwapWGMMA::kNumAccum;
                        constexpr uint32_t groups = kL1 || kMimo128SF ? 1 : 2;
                        constexpr uint32_t pending = kSwapWeightHalves * groups;
                        static_assert(count <= kSwapAccumPerHalf && pending <= 4);
                        if constexpr (!kL1 && groups == 2 && N_SWAP > 32) {
                            // Stream one weight half (2 K64 groups) at a time to keep registers well under 224.
                            float sfa[2][count / 2];
                            #pragma unroll
                            for (uint32_t group = 0; group < 2; ++group) {
                                #pragma unroll
                                for (uint32_t i = 0; i < count / 4; ++i) {
                                    const uint32_t t0 = i * 8 + col_idx * 2, t1 = t0 + 1;
                                    const float a0 = t0 < valid_m ?
                                        ptx::ld_shared(smem_sfa[stage_idx] + group * SFA_TILE_STRIDE + t0) : 0.0f;
                                    const float a1 = t1 < valid_m ?
                                        ptx::ld_shared(smem_sfa[stage_idx] + group * SFA_TILE_STRIDE + t1) : 0.0f;
                                    sfa[group][i * 2 + 0] = a0 * l2_sf;
                                    sfa[group][i * 2 + 1] = a1 * l2_sf;
                                }
                            }
                            float partial[2][count];
                            #pragma unroll
                            for (uint32_t half = 0; half < kSwapWeightHalves; ++half) {
                                #pragma unroll
                                for (uint32_t group = 0; group < 2; ++group) {
                                    #pragma unroll
                                    for (uint32_t i = 0; i < count; ++i)
                                        ptx::warpgroup_fence_operand(partial[group][i]);
                                    ptx::warpgroup_arrive();
                                    #pragma unroll
                                    for (uint32_t k = 0; k < (BLOCK_K / 2) / SwapWGMMA::K; ++k) {
                                        const uint32_t offset = group * (BLOCK_K / 2) + k * SwapWGMMA::K;
                                        auto a = mma::sm90::make_smem_desc(
                                            smem_b[stage_idx] + smem_b_wg_offset + half * 64 * BLOCK_K + offset, 1);
                                        auto b = mma::sm90::make_smem_desc(smem_a[stage_idx] + offset, 1);
                                        SwapWGMMA::wgmma(a, b, partial[group], k);
                                    }
                                    ptx::warpgroup_commit_batch();
                                    #pragma unroll
                                    for (uint32_t i = 0; i < count; ++i)
                                        ptx::warpgroup_fence_operand(partial[group][i]);
                                }
                                ptx::warpgroup_wait<1>();
                                #pragma unroll
                                for (uint32_t i = 0; i < count / 4; ++i) {
                                    const float s0 = sfa[0][i * 2 + 0];
                                    const float s1 = sfa[0][i * 2 + 1];
                                    final_accum[half * kSwapAccumPerHalf + i * 4 + 0] += s0 * partial[0][i * 4 + 0];
                                    final_accum[half * kSwapAccumPerHalf + i * 4 + 1] += s1 * partial[0][i * 4 + 1];
                                    final_accum[half * kSwapAccumPerHalf + i * 4 + 2] += s0 * partial[0][i * 4 + 2];
                                    final_accum[half * kSwapAccumPerHalf + i * 4 + 3] += s1 * partial[0][i * 4 + 3];
                                }
                                ptx::warpgroup_wait<0>();
                                #pragma unroll
                                for (uint32_t i = 0; i < count / 4; ++i) {
                                    const float s0 = sfa[1][i * 2 + 0];
                                    const float s1 = sfa[1][i * 2 + 1];
                                    final_accum[half * kSwapAccumPerHalf + i * 4 + 0] += s0 * partial[1][i * 4 + 0];
                                    final_accum[half * kSwapAccumPerHalf + i * 4 + 1] += s1 * partial[1][i * 4 + 1];
                                    final_accum[half * kSwapAccumPerHalf + i * 4 + 2] += s0 * partial[1][i * 4 + 2];
                                    final_accum[half * kSwapAccumPerHalf + i * 4 + 3] += s1 * partial[1][i * 4 + 3];
                                }
                            }
                            if (lane_idx == 0) empty_barriers[stage_idx]->arrive();
                            return;
                        }
                        float partial[pending][count];
                        #pragma unroll
                        for (uint32_t part = 0; part < pending; ++part) {
                            #pragma unroll
                            for (uint32_t i = 0; i < count; ++i)
                                ptx::warpgroup_fence_operand(partial[part][i]);
                            ptx::warpgroup_arrive();
                            const uint32_t b_row_off = (kL1 && kContiguousL1Weight)
                                ? (((part / groups) * 2 + epilogue_wg_n_idx) * 64 * BLOCK_K)
                                : (smem_b_wg_offset + (part / groups) * 64 * BLOCK_K);
                            #pragma unroll
                            for (uint32_t k = 0; k < BLOCK_K / groups / SwapWGMMA::K; ++k) {
                                const uint32_t offset = (part % groups) * (BLOCK_K / groups) + k * SwapWGMMA::K;
                                auto a = mma::sm90::make_smem_desc(
                                    smem_b[stage_idx] + b_row_off + offset, 1);
                                auto b = mma::sm90::make_smem_desc(smem_a[stage_idx] + offset, 1);
                                SwapWGMMA::wgmma(a, b, partial[part], k);
                            }
                            ptx::warpgroup_commit_batch();
                            #pragma unroll
                            for (uint32_t i = 0; i < count; ++i)
                                ptx::warpgroup_fence_operand(partial[part][i]);
                        }
                        if constexpr (kL1 && kContiguousL1Weight) {
                            float sfa[count / 2];
                            #pragma unroll
                            for (uint32_t i = 0; i < count / 4; ++i) {
                                const uint32_t t0 = i * 8 + col_idx * 2, t1 = t0 + 1;
                                sfa[i * 2 + 0] = t0 < valid_m ? ptx::ld_shared(smem_sfa[stage_idx] + t0) : 0.0f;
                                sfa[i * 2 + 1] = t1 < valid_m ? ptx::ld_shared(smem_sfa[stage_idx] + t1) : 0.0f;
                            }
                            auto consume = [&]<uint32_t Part>() {
                                constexpr uint32_t half = Part / groups;
                                const float w_sf = (half == 0) ? gate_sf : up_sf;
                                ptx::warpgroup_wait<pending - Part - 1>();
                                #pragma unroll
                                for (uint32_t i = 0; i < count / 4; ++i) {
                                    const float s0 = sfa[i * 2 + 0] * w_sf;
                                    const float s1 = sfa[i * 2 + 1] * w_sf;
                                    final_accum[half * kSwapAccumPerHalf + i * 4 + 0] += s0 * partial[Part][i * 4 + 0];
                                    final_accum[half * kSwapAccumPerHalf + i * 4 + 1] += s1 * partial[Part][i * 4 + 1];
                                    final_accum[half * kSwapAccumPerHalf + i * 4 + 2] += s0 * partial[Part][i * 4 + 2];
                                    final_accum[half * kSwapAccumPerHalf + i * 4 + 3] += s1 * partial[Part][i * 4 + 3];
                                }
                            };
                            consume.template operator()<0>();
                            if constexpr (pending > 1) consume.template operator()<1>();
                        } else {
                            float scales[groups][count];
                            #pragma unroll
                            for (uint32_t group = 0; group < groups; ++group) {
                                #pragma unroll
                                for (uint32_t i = 0; i < count / 4; ++i) {
                                    const uint32_t t0 = i * 8 + col_idx * 2, t1 = t0 + 1;
                                    const float a0 = t0 < valid_m ?
                                        ptx::ld_shared(smem_sfa[stage_idx] + group * SFA_TILE_STRIDE + t0) : 0.0f;
                                    const float a1 = t1 < valid_m ?
                                        ptx::ld_shared(smem_sfa[stage_idx] + group * SFA_TILE_STRIDE + t1) : 0.0f;
                                    scales[group][i * 4 + 0] = a0 * (kL1 ? gate_sf : l2_sf);
                                    scales[group][i * 4 + 2] = a0 * (kL1 ? up_sf : l2_sf);
                                    scales[group][i * 4 + 1] = a1 * (kL1 ? gate_sf : l2_sf);
                                    scales[group][i * 4 + 3] = a1 * (kL1 ? up_sf : l2_sf);
                                }
                            }
                            auto consume = [&]<uint32_t Part>() {
                                constexpr uint32_t half = Part / groups, group = Part % groups;
                                ptx::warpgroup_wait<pending - Part - 1>();
                                #pragma unroll
                                for (uint32_t i = 0; i < count; ++i)
                                    final_accum[half * kSwapAccumPerHalf + i] += scales[group][i] * partial[Part][i];
                            };
                            consume.template operator()<0>();
                            if constexpr (pending > 1) consume.template operator()<1>();
                            if constexpr (pending > 2) consume.template operator()<2>();
                            if constexpr (pending > 3) consume.template operator()<3>();
                        }
                        if (lane_idx == 0) empty_barriers[stage_idx]->arrive();
                    };

                    if (block_phase == sched::BlockPhase::Linear1) {
                        if constexpr (kSwapABActive) {
                            const uint32_t n_swap = ((valid_m + 7u) / 8u) * 8u;
                            if constexpr (BLOCK_M <= 32) {
                                if (n_swap <= 8) {
                                    run_swap_ab.template operator()<8, true>();
                                } else if (n_swap <= 16) {
                                    run_swap_ab.template operator()<16, true>();
                                } else if constexpr (BLOCK_M >= 32) {
                                    if (n_swap <= 24) {
                                        run_swap_ab.template operator()<24, true>();
                                    } else {
                                        run_swap_ab.template operator()<32, true>();
                                    }
                                }
                            } else {
                                switch (n_swap) {
                                    case 8:  run_swap_ab.template operator()<8, true>();  break;
                                    case 16: run_swap_ab.template operator()<16, true>(); break;
                                    case 24: run_swap_ab.template operator()<24, true>(); break;
                                    case 32: run_swap_ab.template operator()<32, true>(); break;
                                    case 40: run_swap_ab.template operator()<40, true>(); break;
                                    case 48: run_swap_ab.template operator()<48, true>(); break;
                                    case 56: run_swap_ab.template operator()<56, true>(); break;
                                    default: run_swap_ab.template operator()<64, true>(); break;
                                }
                            }
                        } else {
                            // Single per-128 K-block WGMMA group
                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                            ptx::warpgroup_arrive();
                            #pragma unroll
                            for (uint32_t k = 0; k < BLOCK_K / WGMMA::K; ++ k) {
                                auto desc_a = mma::sm90::make_smem_desc(
                                    smem_a[stage_idx] + smem_a_wg_offset + k * WGMMA::K, 1);
                                auto desc_b = mma::sm90::make_smem_desc(
                                    smem_b[stage_idx] + smem_b_wg_offset + k * WGMMA::K, 1);
                                WGMMA::wgmma(desc_a, desc_b, accum, k);
                            }
                            ptx::warpgroup_commit_batch();
                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                            ptx::warpgroup_wait<0>();

                            if (lane_idx == 0)
                                empty_barriers[stage_idx]->arrive();

                            // L1: gate/up alternate at gran=8 along N; each `i` block of 8
                            // cols belongs entirely to one of {gate, up}, so .x and .y
                            // share the same scalar.
                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                                const float sb = (i & 1u) ? up_sf : gate_sf;
                                final_accum[i*4+0] += scale_a_0_lo * sb * accum[i*4+0];
                                final_accum[i*4+1] += scale_a_0_lo * sb * accum[i*4+1];
                                final_accum[i*4+2] += scale_a_1_lo * sb * accum[i*4+2];
                                final_accum[i*4+3] += scale_a_1_lo * sb * accum[i*4+3];
                            }
                        }
                    } else {
                        if constexpr (kSwapABActive) {
                            DG_STATIC_ASSERT(kL2ActsSFGranK == 64,
                                             "L2 swapAB assumes per-64 activation scales");
                            const uint32_t n_swap = ((valid_m + 7u) / 8u) * 8u;
                            if constexpr (BLOCK_M <= 32) {
                                if (n_swap <= 8) {
                                    run_swap_ab.template operator()<8, false>();
                                } else if (n_swap <= 16) {
                                    run_swap_ab.template operator()<16, false>();
                                } else if constexpr (BLOCK_M >= 32) {
                                    if (n_swap <= 24) {
                                        run_swap_ab.template operator()<24, false>();
                                    } else {
                                        run_swap_ab.template operator()<32, false>();
                                    }
                                }
                            } else {
                                switch (n_swap) {
                                    case 8:  run_swap_ab.template operator()<8, false>();  break;
                                    case 16: run_swap_ab.template operator()<16, false>(); break;
                                    case 24: run_swap_ab.template operator()<24, false>(); break;
                                    case 32: run_swap_ab.template operator()<32, false>(); break;
                                    case 40: run_swap_ab.template operator()<40, false>(); break;
                                    case 48: run_swap_ab.template operator()<48, false>(); break;
                                    case 56: run_swap_ab.template operator()<56, false>(); break;
                                    default: run_swap_ab.template operator()<64, false>(); break;
                                }
                            }
                        } else {
                            // L2: split BLOCK_K=128 into two halves (per-64 SFA), each 2 WGMMAs.
                            // First half: K=0..63, SFA = scale_a_*_lo
                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                            ptx::warpgroup_arrive();
                            #pragma unroll
                            for (uint32_t k = 0; k < (kMimo128SF ? BLOCK_K : BLOCK_K / 2) / WGMMA::K; ++ k) {
                                auto desc_a = mma::sm90::make_smem_desc(
                                    smem_a[stage_idx] + smem_a_wg_offset + k * WGMMA::K, 1);
                                auto desc_b = mma::sm90::make_smem_desc(
                                    smem_b[stage_idx] + smem_b_wg_offset + k * WGMMA::K, 1);
                                WGMMA::wgmma(desc_a, desc_b, accum, k);
                            }
                            ptx::warpgroup_commit_batch();
                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                            ptx::warpgroup_wait<0>();

                            // L2 first half: single scalar `l2_sf` broadcast across N.
                            #pragma unroll
                            for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                                final_accum[i*4+0] += scale_a_0_lo * l2_sf * accum[i*4+0];
                                final_accum[i*4+1] += scale_a_0_lo * l2_sf * accum[i*4+1];
                                final_accum[i*4+2] += scale_a_1_lo * l2_sf * accum[i*4+2];
                                final_accum[i*4+3] += scale_a_1_lo * l2_sf * accum[i*4+3];
                            }

                            if constexpr (not kMimo128SF) {
                                // Second half: K=64..127, SFA = scale_a_*_hi
                                #pragma unroll
                                for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                ptx::warpgroup_arrive();
                                #pragma unroll
                                for (uint32_t k = 0; k < (BLOCK_K / 2) / WGMMA::K; ++ k) {
                                    const uint32_t k_off = (BLOCK_K / 2) + k * WGMMA::K;
                                    auto desc_a = mma::sm90::make_smem_desc(
                                        smem_a[stage_idx] + smem_a_wg_offset + k_off, 1);
                                    auto desc_b = mma::sm90::make_smem_desc(
                                        smem_b[stage_idx] + smem_b_wg_offset + k_off, 1);
                                    WGMMA::wgmma(desc_a, desc_b, accum, k);
                                }
                                ptx::warpgroup_commit_batch();
                                #pragma unroll
                                for (uint32_t i = 0; i < kAccumPerThread; ++ i) ptx::warpgroup_fence_operand(accum[i]);
                                ptx::warpgroup_wait<0>();


                                // L2 second half: same broadcast scalar `l2_sf`.
                                #pragma unroll
                                for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                                    final_accum[i*4+0] += scale_a_0_hi * l2_sf * accum[i*4+0];
                                    final_accum[i*4+1] += scale_a_0_hi * l2_sf * accum[i*4+1];
                                    final_accum[i*4+2] += scale_a_1_hi * l2_sf * accum[i*4+2];
                                    final_accum[i*4+3] += scale_a_1_hi * l2_sf * accum[i*4+3];
                                }
                            }

                            if constexpr (kMimo128SF) {
                                if (lane_idx == 0)
                                    empty_barriers[stage_idx]->arrive();
                            }
                        }
                    }
                }
            }

            // Skip epilogue when block is past valid M (still must release via empty)
            if (row_base >= valid_m) {
                if (block_phase == sched::BlockPhase::Linear1) {
                    if constexpr (not kL2ArrivalCounter)
                        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                } else {
                    if constexpr (kL2EpilogueRequiresFullSync)
                        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                }
                return;
            }

            if (block_phase == sched::BlockPhase::Linear1) {
                // Preserve the original FastLLM FP32 FC1 and weighted SwiGLU quantization.
                if constexpr (kSwapABActive) {
                    auto silu = [](float x) -> float {
                        const float e = kFastMath ? __expf(-x) : expf(-x);
                        const float sig = kFastMath ? math::fast_rcp(1.0f + e) : 1.0f / (1.0f + e);
                        return x * sig;
                    };
                    auto clamp_gate = [](float& x) {
                        if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity())
                            x = cute::min(x, kActivationClamp);
                    };
                    auto clamp_up = [](float& x) {
                        if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity())
                            x = cute::min(cute::max(x, -kActivationClamp), kActivationClamp);
                    };

                    if constexpr (kContiguousL1Weight) {
                        const uint32_t out_col_r0 = wg_l1_out_n_offset + r_0;
                        const uint32_t out_col_r1 = wg_l1_out_n_offset + r_1;
                        auto store_l1_contig_chunk = [&](const uint32_t& i) {
                            const uint32_t token_0 = i * 8 + col_idx * 2;
                            const uint32_t token_1 = token_0 + 1;
                            if (token_0 < valid_m) {
                                const float w0 = *l1_topk_weights_buffer.get_data_buffer(m_idx + token_0).get_base_ptr<float>();
                                float g00 = final_accum[0 * kSwapAccumPerHalf + i * 4 + 0];
                                float u00 = final_accum[1 * kSwapAccumPerHalf + i * 4 + 0];
                                float g10 = final_accum[0 * kSwapAccumPerHalf + i * 4 + 2];
                                float u10 = final_accum[1 * kSwapAccumPerHalf + i * 4 + 2];
                                clamp_gate(g00); clamp_up(u00);
                                clamp_gate(g10); clamp_up(u10);
                                smem_cd_swap_l1_fp32[token_0 * L1_OUT_BLOCK_N + out_col_r0] = silu(g00) * u00 * w0;
                                smem_cd_swap_l1_fp32[token_0 * L1_OUT_BLOCK_N + out_col_r1] = silu(g10) * u10 * w0;
                            }
                            if (token_1 < valid_m) {
                                const float w1 = *l1_topk_weights_buffer.get_data_buffer(m_idx + token_1).get_base_ptr<float>();
                                float g01 = final_accum[0 * kSwapAccumPerHalf + i * 4 + 1];
                                float u01 = final_accum[1 * kSwapAccumPerHalf + i * 4 + 1];
                                float g11 = final_accum[0 * kSwapAccumPerHalf + i * 4 + 3];
                                float u11 = final_accum[1 * kSwapAccumPerHalf + i * 4 + 3];
                                clamp_gate(g01); clamp_up(u01);
                                clamp_gate(g11); clamp_up(u11);
                                smem_cd_swap_l1_fp32[token_1 * L1_OUT_BLOCK_N + out_col_r0] = silu(g01) * u01 * w1;
                                smem_cd_swap_l1_fp32[token_1 * L1_OUT_BLOCK_N + out_col_r1] = silu(g11) * u11 * w1;
                            }
                        };
                        const uint32_t num_swap_token_chunks = (valid_m + 7u) / 8u;
                        store_l1_contig_chunk(0);
                        if (valid_m > 8) {
                            #pragma unroll
                            for (uint32_t i = 1; i < kSwapABTokenChunks; ++ i) {
                                if (i < num_swap_token_chunks)
                                    store_l1_contig_chunk(i);
                            }
                        }
                    } else {
                    #pragma unroll
                    for (uint32_t half = 0; half < kSwapWeightHalves; ++half) {
                        const uint32_t out_col_base =
                            wg_l1_out_n_offset + half * 32 + warp_idx_in_wg * 8 + row_idx;
                        auto store_l1_swap_chunk = [&](const uint32_t& i) {
                            const uint32_t token_0 = i * 8 + col_idx * 2;
                            const uint32_t token_1 = token_0 + 1;
                            if (token_0 < valid_m) {
                                float g0 = final_accum[half * kSwapAccumPerHalf + i * 4 + 0];
                                float u0 = final_accum[half * kSwapAccumPerHalf + i * 4 + 2];
                                clamp_gate(g0);
                                clamp_up(u0);
                                smem_cd_swap_l1_fp32[token_0 * L1_OUT_BLOCK_N + out_col_base] =
                                    silu(g0) * u0 * *l1_topk_weights_buffer.get_data_buffer(m_idx + token_0).get_base_ptr<float>();
                            }
                            if (token_1 < valid_m) {
                                float g1 = final_accum[half * kSwapAccumPerHalf + i * 4 + 1];
                                float u1 = final_accum[half * kSwapAccumPerHalf + i * 4 + 3];
                                clamp_gate(g1);
                                clamp_up(u1);
                                smem_cd_swap_l1_fp32[token_1 * L1_OUT_BLOCK_N + out_col_base] =
                                    silu(g1) * u1 * *l1_topk_weights_buffer.get_data_buffer(m_idx + token_1).get_base_ptr<float>();
                            }
                        };

                        const uint32_t num_swap_token_chunks = (valid_m + 7u) / 8u;
                        store_l1_swap_chunk(0);
                        if (valid_m > 8) {
                            #pragma unroll
                            for (uint32_t i = 1; i < kSwapABTokenChunks; ++ i) {
                                if (i < num_swap_token_chunks)
                                    store_l1_swap_chunk(i);
                            }
                        }
                    }
                    }

                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);

                    for (uint32_t item = epilogue_warp_idx;
                         item < valid_m * (L1_OUT_BLOCK_N / 64); item += kNumEpilogueWarps) {
                        const uint32_t token = item / (L1_OUT_BLOCK_N / 64);
                        const uint32_t group = item % (L1_OUT_BLOCK_N / 64);
                        const uint32_t column_base = group * 64;
                        float amax = 0.0f;
                        #pragma unroll
                        for (uint32_t col = lane_idx; col < 64; col += 32) {
                            const float v = smem_cd_swap_l1_fp32[token * L1_OUT_BLOCK_N + column_base + col];
                            amax = cute::max(amax, cute::abs(v));
                        }
                        amax = math::warp_reduce<32, false>(amax, math::ReduceMax<float>());
                        float2 sf_pair, sf_inv_pair;
                        sm90_fp8_mega_moe_get_e4m3_sf_and_sf_inv({amax, amax}, sf_pair, sf_inv_pair);
                        const uint32_t token_idx = pool_block_idx * SF_BLOCK_M + token;
                        if (lane_idx == 0) {
                            auto sf_base_ptr = l2_sf_buffer.get_base_ptr<float>();
                            sf_base_ptr[(n_block_idx * (L1_OUT_BLOCK_N / 64) + group) * kNumPaddedSFPoolTokens + token_idx] = sf_pair.x;
                        }
                        const uint32_t col = column_base + lane_idx * 2;
                        const float v0 = smem_cd_swap_l1_fp32[token * L1_OUT_BLOCK_N + col] * sf_inv_pair.x;
                        const float v1 = smem_cd_swap_l1_fp32[token * L1_OUT_BLOCK_N + col + 1] * sf_inv_pair.x;
                        const __nv_fp8x2_e4m3 pair(make_float2(v0, v1));
                        *reinterpret_cast<uint16_t*>(smem_cd_swap_l1_fp8 + token * L1_OUT_BLOCK_N + col) = pair.__x;
                    }

                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);

                    if (epilogue_wg_n_idx == 0 and warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                        cute::tma_store_fence();
                        cute::SM90_TMA_STORE_2D::copy(
                            &tensor_map_l1_output,
                            smem_cd_swap_l1_fp8,
                            n_block_idx * L1_OUT_BLOCK_N,
                            m_idx);
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                    ptx::tma_store_wait<0>();

                    if constexpr (kL2ArrivalCounter) {
                        if (epilogue_wg_n_idx == 0 and warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                            ptx::red_add_rel(
                                reinterpret_cast<uint32_t*>(workspace.get_l2_arrival_mask_ptr(pool_block_idx)),
                                kWarpgroupSplitN);
                        }
                    } else {
                        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                        if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                            ptx::red_or_rel_gpu(
                                workspace.get_l2_arrival_mask_ptr(pool_block_idx),
                                1ull << n_block_idx);
                        }
                    }
                    __syncwarp();
                    if constexpr (kL2ArrivalCounter)
                        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                } else {

                // ---------------- L1 EPILOGUE: activation + FP8 quantize + TMA store ----------------
                // Layout in `final_accum`:
                //   kAccumPerThread/4 chunks, each chunk = 4 floats per thread =
                //   (r0c0, r0c1, r1c0, r1c1).
                //   Gate and up chunks alternate; pair `p` uses chunks 2p and 2p+1.
                //
                // For each pair we produce 4 post-SwiGLU floats per thread, mapped to
                // output cols (p*8 + col_idx*2 + {0,1}) for both r0 and r1.

                constexpr uint32_t kNumPairs = kAccumPerThread / 8;
                float sf_r0, sf_inv_r0;
                float sf_r1, sf_inv_r1;

                float swiglu_r0[kNumPairs][2];
                float swiglu_r1[kNumPairs][2];
                float amax_r0 = 0.0f, amax_r1 = 0.0f;

                auto clamp_gate = [](float& x) {
                    if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity())
                        x = cute::min(x, kActivationClamp);
                };
                auto clamp_up = [](float& x) {
                    if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity())
                        x = cute::min(cute::max(x, -kActivationClamp), kActivationClamp);
                };
                auto silu = [](float x) -> float {
                    const float e = kFastMath ? __expf(-x) : expf(-x);
                    const float sig = kFastMath ? math::fast_rcp(1.0f + e) : 1.0f / (1.0f + e);
                    return x * sig;
                };

                #pragma unroll
                for (uint32_t p = 0; p < kNumPairs; ++ p) {
                    const uint32_t gate = 2 * p, up = 2 * p + 1;

                    float g_r0_c0 = final_accum[gate*4 + 0];
                    float g_r0_c1 = final_accum[gate*4 + 1];
                    float g_r1_c0 = final_accum[gate*4 + 2];
                    float g_r1_c1 = final_accum[gate*4 + 3];
                    float u_r0_c0 = final_accum[up*4   + 0];
                    float u_r0_c1 = final_accum[up*4   + 1];
                    float u_r1_c0 = final_accum[up*4   + 2];
                    float u_r1_c1 = final_accum[up*4   + 3];
                    clamp_gate(g_r0_c0);
                    clamp_gate(g_r0_c1);
                    clamp_gate(g_r1_c0);
                    clamp_gate(g_r1_c1);
                    clamp_up(u_r0_c0);
                    clamp_up(u_r0_c1);
                    clamp_up(u_r1_c0);
                    clamp_up(u_r1_c1);

                    if (valid_r0) {
                        swiglu_r0[p][0] = __bfloat162float(__float2bfloat16_rn(silu(g_r0_c0) * u_r0_c0));
                        swiglu_r0[p][1] = __bfloat162float(__float2bfloat16_rn(silu(g_r0_c1) * u_r0_c1));
                        amax_r0 = cute::max(amax_r0, cute::max(cute::abs(swiglu_r0[p][0]), cute::abs(swiglu_r0[p][1])));
                    } else {
                        swiglu_r0[p][0] = 0.0f;
                        swiglu_r0[p][1] = 0.0f;
                    }
                    if (valid_r1) {
                        swiglu_r1[p][0] = __bfloat162float(__float2bfloat16_rn(silu(g_r1_c0) * u_r1_c0));
                        swiglu_r1[p][1] = __bfloat162float(__float2bfloat16_rn(silu(g_r1_c1) * u_r1_c1));
                        amax_r1 = cute::max(amax_r1, cute::max(cute::abs(swiglu_r1[p][0]), cute::abs(swiglu_r1[p][1])));
                    } else {
                        swiglu_r1[p][0] = 0.0f;
                        swiglu_r1[p][1] = 0.0f;
                    }
                }

                // Reduce amax across the 4 col-lanes that share the same row. In the
                // SM90 WGMMA output layout, lanes with the same `lane_idx >> 2` and
                // different `lane_idx & 3` partition the WG-owned output columns for
                // the same r_0/r_1, so this is an INTRA-group reduction
                // (`warp_reduce<4, false>`). Using `<4, true>` would instead merge
                // amax across 8 different rows -- giving wrong per-row SF.
                amax_r0 = math::warp_reduce<4, false>(amax_r0, math::ReduceMax<float>());
                amax_r1 = math::warp_reduce<4, false>(amax_r1, math::ReduceMax<float>());

                // Phase 2: cross-WG amax. When two N-split warpgroups share one
                // per-64 SF group, each WG so far only saw its own
                // WG_L1_OUT_BLOCK_N columns; the true per-row amax spans both
                // halves. Reduce across both warpgroups through a small smem
                // scratch (carved from the upper, currently-unused half of the
                // CD staging region) so BOTH WGs quantize with the SAME SF.
                if constexpr (kSplitNSharesSF) {
                    float* amax_scratch = reinterpret_cast<float*>(
                        reinterpret_cast<uint8_t*>(smem_cd_l1) + SMEM_CD_SIZE / 2);
                    #pragma unroll
                    for (uint32_t i = epilogue_thread_idx; i < BLOCK_M; i += kNumEpilogueThreads)
                        amax_scratch[i] = 0.0f;
                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                    if (col_idx == 0) {
                        atomicMax(reinterpret_cast<unsigned int*>(&amax_scratch[r_0]), __float_as_uint(amax_r0));
                        atomicMax(reinterpret_cast<unsigned int*>(&amax_scratch[r_1]), __float_as_uint(amax_r1));
                    }
                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                    amax_r0 = amax_scratch[r_0];
                    amax_r1 = amax_scratch[r_1];
                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                }

                // MiMo uses one FP32 activation scale per 128 channels. Share
                // amax between the two N warpgroups while preserving per-WG stores
                // and the existing pair of per-64 scale slots consumed by FC2.
                if constexpr (kHidden == 4096 and kIntermediateHidden == 2048) {
                    DG_STATIC_ASSERT(WG_L1_OUT_BLOCK_N == 64 and kWarpgroupSplitN == 2, "MiMo requires a 128-channel activation group");
                    float* amax_scratch = reinterpret_cast<float*>(
                        reinterpret_cast<uint8_t*>(smem_cd_l1) + SMEM_CD_SIZE / 2);
                    if (col_idx == 0) {
                        amax_scratch[row_offset_r0 * 2 + epilogue_wg_n_idx] = amax_r0;
                        amax_scratch[row_offset_r1 * 2 + epilogue_wg_n_idx] = amax_r1;
                    }
                    // Each M pair synchronizes independently: a wholly padded M
                    // pair exits above and must not be included in this barrier.
                    const uint32_t pair_barrier = kEpilogueWGBarrierStartIdx + epilogue_wg_m_idx * 2;
                    ptx::sync_aligned(256, pair_barrier);
                    amax_r0 = cute::max(amax_scratch[row_offset_r0 * 2], amax_scratch[row_offset_r0 * 2 + 1]);
                    amax_r1 = cute::max(amax_scratch[row_offset_r1 * 2], amax_scratch[row_offset_r1 * 2 + 1]);
                    ptx::sync_aligned(256, pair_barrier);
                }

                // Compute SF and inverse SF for each row
                float2 amax_pair = {amax_r0, amax_r1};
                float2 sf_pair, sf_inv_pair;
                sm90_fp8_mega_moe_get_e4m3_sf_and_sf_inv(amax_pair, sf_pair, sf_inv_pair);
                sf_r0 = sf_pair.x; sf_inv_r0 = sf_inv_pair.x;
                sf_r1 = sf_pair.y; sf_inv_r1 = sf_inv_pair.y;

                // Quantize and write to the shared-memory staging tile.
                auto* smem_cd_l1_wg = smem_cd_l1 + smem_cd_l1_wg_offset;
                DG_STATIC_ASSERT(kNumPairs % 2 == 0, "L1 staging stores two 8-byte chunks at once");
                #pragma unroll
                for (uint32_t p_base = 0; p_base < kNumPairs; p_base += 2) {
                    uint16_t r0_bits[2], r1_bits[2];
                    #pragma unroll
                    for (uint32_t q = 0; q < 2; ++ q) {
                        const uint32_t p = p_base + q;
                        const float v00 = swiglu_r0[p][0] * sf_inv_r0;
                        const float v01 = swiglu_r0[p][1] * sf_inv_r0;
                        const float v10 = swiglu_r1[p][0] * sf_inv_r1;
                        const float v11 = swiglu_r1[p][1] * sf_inv_r1;

                        const __nv_fp8x2_e4m3 r0_pair(make_float2(v00, v01));
                        const __nv_fp8x2_e4m3 r1_pair(make_float2(v10, v11));
                        r0_bits[q] = valid_r0 ? r0_pair.__x : 0u;
                        r1_bits[q] = valid_r1 ? r1_pair.__x : 0u;
                    }

                    #pragma unroll
                    for (uint32_t q = 0; q < 2; ++ q) {
                        const uint32_t p = p_base + q;
                        const uint32_t col = p * 8 + col_idx * 2;
                        auto* p0 = reinterpret_cast<uint16_t*>(
                            smem_cd_l1_wg + r_0 * WG_SMEM_CD_L1_STRIDE_N + col);
                        auto* p1 = reinterpret_cast<uint16_t*>(
                            smem_cd_l1_wg + r_1 * WG_SMEM_CD_L1_STRIDE_N + col);
                        if (valid_r0)
                            *p0 = r0_bits[q];
                        if (valid_r1)
                            *p1 = r1_bits[q];
                    }
                }

                // Write SF as float at `[token, n_block_idx]` in L2 acts SF buffer (per-64 layout).
                // Each row is contributed by lanes col_idx in {0..3}; only col_idx == 0 writes.
                // In the shared-SF split both warpgroups own the same per-64 group and rows, so
                // only the first N-split warpgroup publishes the SF slot to avoid a write race.
                if (col_idx == 0 and (not kSplitNSharesSF or epilogue_wg_n_idx == 0)) {
                    auto sf_base_ptr = l2_sf_buffer.get_base_ptr<float>();
                    // SF buffer is (kNumPaddedSFPoolTokens x kIntermediateHidden/64), MN-major:
                    //   addr[k_idx * num_padded_sf_pool_tokens + token_idx]
                    const uint32_t token_r0 = pool_block_idx * SF_BLOCK_M + row_offset_r0;
                    const uint32_t token_r1 = pool_block_idx * SF_BLOCK_M + row_offset_r1;
                    const uint32_t k_sf_idx = sf_n_block_idx;  // one per-64 post-SwiGLU group
                    if (valid_r0)
                        sf_base_ptr[k_sf_idx * kNumPaddedSFPoolTokens + token_r0] = sf_r0;
                    if (valid_r1)
                        sf_base_ptr[k_sf_idx * kNumPaddedSFPoolTokens + token_r1] = sf_r1;
                }

                // Sync the warpgroup before TMA store. In the shared-tile split
                // both N-split warpgroups must finish writing their halves of the
                // joint L1-output tile, so sync across all epilogue threads.
                if constexpr (kSplitNSharesSF)
                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                else
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                // Issue TMA store of the entire tile. Padding rows beyond
                // `valid_m` are written with stale/garbage FP8 to the L1-output
                // pool buffer, but they are never consumed downstream: the L2
                // GEMM tile loads them, but its NVLink-scatter epilogue is
                // gated by `m_idx_in_block >= valid_m`, and stale SF in the
                // padding rows can produce NaN accumulators that simply stay
                // in registers (only valid rows are converted to BF16 and
                // STSM'd into smem). Using TMA for partial tiles is a large
                // win for low-batch / decode where every tile is partial.
                if constexpr (kSplitNSharesSF) {
                    // One combined store of the joint L1_OUT_BLOCK_N tile, issued
                    // by the first N-split warpgroup once both halves are staged.
                    if (epilogue_wg_n_idx == 0 and warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                        const uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N;
                        cute::tma_store_fence();
                        cute::SM90_TMA_STORE_2D::copy(
                            &tensor_map_l1_output,
                            smem_cd_l1,
                            out_n_idx,
                            m_idx + row_base);
                        cute::tma_store_arrive();
                    }
                } else {
                    if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                        const uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N + wg_l1_out_n_offset;
                        cute::tma_store_fence();
                        cute::SM90_TMA_STORE_2D::copy(
                            &tensor_map_l1_output,
                            smem_cd_l1 + smem_cd_l1_wg_offset,
                            out_n_idx,
                            m_idx + row_base);
                        cute::tma_store_arrive();
                    }
                }
                __syncwarp();
                ptx::tma_store_wait<0>();

                // Notify L2 that this L1 output (and SF) is ready. Counter mode lets
                // independent WG tiles publish arrivals without the CTA-wide barrier
                // needed before the single bit-mask update.
                if constexpr (kL2ArrivalCounter) {
                    if constexpr (kSplitNSharesSF) {
                        // The combined tile counts for both N-split warpgroups; the
                        // storing warpgroup publishes all kWarpgroupSplitN arrivals
                        // after its TMA store has drained.
                        if (epilogue_wg_n_idx == 0 and warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                            ptx::red_add_rel(
                                reinterpret_cast<uint32_t*>(workspace.get_l2_arrival_mask_ptr(pool_block_idx)),
                                kWarpgroupSplitN);
                        }
                    } else if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                        ptx::red_add_rel(
                            reinterpret_cast<uint32_t*>(workspace.get_l2_arrival_mask_ptr(pool_block_idx)), 1);
                    }
                } else {
                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                    if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                        ptx::red_or_rel_gpu(
                            workspace.get_l2_arrival_mask_ptr(pool_block_idx),
                            1ull << n_block_idx);
                    }
                }
                __syncwarp();
                // In the shared-tile split only the first warpgroup issues and
                // drains the combined TMA store; gate the other warpgroup so it
                // cannot overwrite the joint smem tile in the next block until
                // that store has drained.
                if constexpr (kSplitNSharesSF)
                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                }
            } else {
                // ---------------- L2 EPILOGUE: BF16 cast + NVLink scatter ----------------
                constexpr uint32_t kNumRowsPerWarp = WG_BLOCK_M / 8;

                const uint32_t row_in_warp_block = lane_idx / 16;  // 0 or 1
                const uint32_t lane_in_row = lane_idx % 16;
                const uint32_t cols_per_lane = WG_BLOCK_N / 16;

                if constexpr (kSwapABActive and BLOCK_M <= 64 and kNumEpilogueThreads == 256) {
                    const uint32_t num_swap_token_chunks = (valid_m + 7u) / 8u;
                    #pragma unroll
                    for (uint32_t i = 0; i < kSwapABTokenChunks; ++i) {
                        if (i >= num_swap_token_chunks) break;
                        #pragma unroll
                        for (uint32_t token_half = 0; token_half < 2; ++token_half) {
                            const uint32_t token = i * 8 + col_idx * 2 + token_half;
                            const bool valid_token = token < valid_m;
                            float weight = 1.0f;
                            uint4* destination;
                            if (valid_token) {
                                if constexpr (kMimo128SF)
                                    weight = *l1_topk_weights_buffer.get_data_buffer(m_idx + token).get_base_ptr<float>();
                                const auto metadata = *workspace.get_token_src_metadata_ptr(m_idx + token);
                                const auto dst_token = combine_token_buffer.get_rank_buffer(metadata.topk_idx)
                                    .get_data_buffer(metadata.token_idx);
                                auto ptr = math::advance_ptr<uint4>(dst_token.get_base_ptr(),
                                    (n_idx + wg_n_offset + warp_idx_in_wg * 16) * sizeof(nv_bfloat16));
                                destination = sym_buffer.map(ptr, metadata.rank_idx);
                            }
                            #pragma unroll
                            for (uint32_t half = 0; half < kSwapWeightHalves; ++half) {
                                float lo = final_accum[half * kSwapAccumPerHalf + i * 4 + token_half];
                                float hi = final_accum[half * kSwapAccumPerHalf + i * 4 + 2 + token_half];
                                if constexpr (kMimo128SF) {
                                    lo *= weight;
                                    hi *= weight;
                                }
                                float peer_lo = __shfl_xor_sync(0xffffffff, lo, 4);
                                float peer_hi = __shfl_xor_sync(0xffffffff, hi, 4);
                                const uint32_t packed = (row_idx & 1u)
                                    ? math::cast_into_bf16_and_pack(peer_hi, hi)
                                    : math::cast_into_bf16_and_pack(lo, peer_lo);
                                const uint4 value = make_uint4(packed,
                                    __shfl_xor_sync(0xffffffff, packed, 8),
                                    __shfl_xor_sync(0xffffffff, packed, 16),
                                    __shfl_xor_sync(0xffffffff, packed, 24));
                                // Adjacent lanes in the output-column group publish
                                // a complete 32-byte sector for each token.
                                if (valid_token and row_idx < 2) {
                                    auto ptr = destination + half * 8 + row_idx;
                                    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                                        :: "l"(ptr), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w) : "memory");
                                }
                            }
                        }
                    }
                    if constexpr (kL2EpilogueRequiresFullSync)
                        ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                    return;
                }
                if constexpr (kSwapABActive) {
                    auto store_bf16 = [&](const uint32_t& token, const uint32_t& col, float value) {
                        smem_cd_l2[smem_cd_l2_wg_offset + token * WG_BLOCK_N + col] =
                            __float2bfloat16_rn(value);
                    };

                    #pragma unroll
                    for (uint32_t half = 0; half < kSwapWeightHalves; ++half) {
                        auto store_l2_swap_chunk = [&](const uint32_t& i) {
                            const uint32_t token_0 = i * 8 + col_idx * 2;
                            const uint32_t token_1 = token_0 + 1;
                            if (token_0 < valid_m) {
                                store_bf16(token_0, half * 64 + r_0, final_accum[half * kSwapAccumPerHalf + i * 4 + 0]);
                                store_bf16(token_0, half * 64 + r_1, final_accum[half * kSwapAccumPerHalf + i * 4 + 2]);
                            }
                            if (token_1 < valid_m) {
                                store_bf16(token_1, half * 64 + r_0, final_accum[half * kSwapAccumPerHalf + i * 4 + 1]);
                                store_bf16(token_1, half * 64 + r_1, final_accum[half * kSwapAccumPerHalf + i * 4 + 3]);
                            }
                        };

                        const uint32_t num_swap_token_chunks = (valid_m + 7u) / 8u;
                        store_l2_swap_chunk(0);
                        if (valid_m > 8) {
                            #pragma unroll
                            for (uint32_t i = 1; i < kSwapABTokenChunks; ++ i) {
                                if (i < num_swap_token_chunks)
                                    store_l2_swap_chunk(i);
                            }
                        }
                    }
                } else {
                    const float weight_r0 = valid_r0 ? *l1_topk_weights_buffer
                        .get_data_buffer(m_idx + row_offset_r0).get_base_ptr<float>() : 0.0f;
                    const float weight_r1 = valid_r1 ? *l1_topk_weights_buffer
                        .get_data_buffer(m_idx + row_offset_r1).get_base_ptr<float>() : 0.0f;
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread / 4; ++ i) {
                        final_accum[i * 4 + 0] *= weight_r0;
                        final_accum[i * 4 + 1] *= weight_r0;
                        final_accum[i * 4 + 2] *= weight_r1;
                        final_accum[i * 4 + 3] *= weight_r1;
                    }
                    if constexpr (kMimo128SF and BLOCK_M == 64 and kNumEpilogueThreads == 256) {
                        uint4* destinations[2];
                        #pragma unroll
                        for (uint32_t row = 0; row < 2; ++row) {
                            const uint32_t token = row == 0 ? row_offset_r0 : row_offset_r1;
                            if (token < valid_m) {
                                const auto metadata = *workspace.get_token_src_metadata_ptr(m_idx + token);
                                const auto dst_token = combine_token_buffer.get_rank_buffer(metadata.topk_idx)
                                    .get_data_buffer(metadata.token_idx);
                                auto ptr = math::advance_ptr<uint4>(dst_token.get_base_ptr(),
                                    (n_idx + wg_n_offset) * sizeof(nv_bfloat16));
                                destinations[row] = sym_buffer.map(ptr, metadata.rank_idx);
                            }
                        }
                        #pragma unroll
                        for (uint32_t i = 0; i < kAccumPerThread / 8; ++i) {
                            #pragma unroll
                            for (uint32_t row = 0; row < 2; ++row) {
                                const uint32_t lo = math::cast_into_bf16_and_pack(
                                    final_accum[i * 8 + row * 2], final_accum[i * 8 + row * 2 + 1]);
                                const uint32_t hi = math::cast_into_bf16_and_pack(
                                    final_accum[i * 8 + row * 2 + 4], final_accum[i * 8 + row * 2 + 5]);
                                const uint32_t peer_lo = __shfl_xor_sync(0xffffffff, lo, 1);
                                const uint32_t peer_hi = __shfl_xor_sync(0xffffffff, hi, 1);
                                const uint32_t x = (col_idx & 1u) ? peer_hi : lo;
                                const uint32_t y = (col_idx & 1u) ? hi : peer_lo;
                                const uint4 packed = make_uint4(x, y,
                                    __shfl_xor_sync(0xffffffff, x, 2),
                                    __shfl_xor_sync(0xffffffff, y, 2));
                                // Two lanes publish adjacent 16-byte vectors per
                                // row, preserving complete 32-byte NVLink sectors.
                                if ((row == 0 ? valid_r0 : valid_r1) and col_idx < 2) {
                                    auto ptr = destinations[row] + i * 2 + col_idx;
                                    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                                        :: "l"(ptr), "r"(packed.x), "r"(packed.y), "r"(packed.z), "r"(packed.w)
                                        : "memory");
                                }
                            }
                        }
                        if constexpr (kL2EpilogueRequiresFullSync)
                            ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                        return;
                    }
                    // STSM into smem_cd_l2 (BF16). Reuse SM100 column-swizzle layout.
                    #pragma unroll
                    for (uint32_t i = 0; i < kAccumPerThread / 8; ++ i) {
                        // Each i consumes 8 floats (one 16x256b chunk in SM100 terms).
                        // For SM90 WGMMA layout, 8 floats per i correspond to 2 chunks of 4 floats:
                        //   final_accum[i*8 + (0..3)] = chunk 2i: (r0c0, r0c1, r1c0, r1c1)
                        //   final_accum[i*8 + (4..7)] = chunk 2i+1: same shape
                        const uint32_t chunk_lo = 2 * i, chunk_hi = 2 * i + 1;

                        auto write_pair = [&](uint32_t row, uint32_t col, uint32_t packed) {
                            auto smem_ptr = smem_cd_l2
                                + smem_cd_l2_wg_offset
                                + row * WG_BLOCK_N
                                + col;
                            // BF16 STS: 2 bf16 elements
                            *reinterpret_cast<uint32_t*>(smem_ptr) = packed;
                        };
                        if (valid_r0) {
                            const uint32_t r0_lo = math::cast_into_bf16_and_pack(
                                final_accum[chunk_lo*4 + 0], final_accum[chunk_lo*4 + 1]);
                            const uint32_t r0_hi = math::cast_into_bf16_and_pack(
                                final_accum[chunk_hi*4 + 0], final_accum[chunk_hi*4 + 1]);
                            write_pair(r_0, chunk_lo * 8 + col_idx * 2, r0_lo);
                            write_pair(r_0, chunk_hi * 8 + col_idx * 2, r0_hi);
                        }
                        if (valid_r1) {
                            const uint32_t r1_lo = math::cast_into_bf16_and_pack(
                                final_accum[chunk_lo*4 + 2], final_accum[chunk_lo*4 + 3]);
                            const uint32_t r1_hi = math::cast_into_bf16_and_pack(
                                final_accum[chunk_hi*4 + 2], final_accum[chunk_hi*4 + 3]);
                            write_pair(r_1, chunk_lo * 8 + col_idx * 2, r1_lo);
                            write_pair(r_1, chunk_hi * 8 + col_idx * 2, r1_hi);
                        }
                    }
                }

                // In the normal layout each warp writes and then scatters its
                // own 16-row slice. swapAB writes by output-column ownership
                // instead, so a token row is produced by the whole warpgroup.
                if constexpr (kSwapABActive)
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                else
                    __syncwarp();

                // Scatter to remote ranks via NVLink (one row per warp-pair)
                // Each warpgroup-warp covers 8 unique rows x 2 (r_0 + r_1 doubled by warps)
                // Lane group of 16 within a warp -> 1 row.
                // Each lane copies `cols_per_lane` BF16 (= cols_per_lane*2 bytes) as one
                // vector. WG_BLOCK_N=128 -> 8 BF16 = uint4; WG_BLOCK_N=64 -> 4 BF16 = uint2.
                using ScatterVec = std::conditional_t<(WG_BLOCK_N <= 64), uint2, uint4>;
                DG_STATIC_ASSERT(cols_per_lane * sizeof(nv_bfloat16) == sizeof(ScatterVec),
                                 "Scatter vector width must match cols_per_lane");
                #pragma unroll
                for (uint32_t j = 0; j < kNumRowsPerWarp; ++ j) {
                    const uint32_t row_in_wg = warp_idx_in_wg * 16 + j * 2 + row_in_warp_block;
                    const uint32_t m_idx_in_block = row_base + row_in_wg;
                    if (m_idx_in_block >= valid_m) break;

                    // Read cols_per_lane BF16 (= one ScatterVec) from smem
                    auto smem_ptr = smem_cd_l2
                        + smem_cd_l2_wg_offset
                        + row_in_wg * WG_BLOCK_N
                        + lane_in_row * cols_per_lane;
                    const auto packed = *reinterpret_cast<ScatterVec*>(smem_ptr);

                    const auto src_metadata = *workspace.get_token_src_metadata_ptr(m_idx + m_idx_in_block);
                    const uint32_t dst_rank_idx = src_metadata.rank_idx;
                    const uint32_t dst_token_idx = src_metadata.token_idx;
                    const uint32_t dst_topk_idx = src_metadata.topk_idx;
                    const auto dst_token = combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                           .get_data_buffer(dst_token_idx);
                    auto dst_ptr = math::advance_ptr<ScatterVec>(
                        dst_token.get_base_ptr(),
                        (n_idx + wg_n_offset) * sizeof(nv_bfloat16) + lane_in_row * sizeof(ScatterVec));
                    *sym_buffer.map(dst_ptr, dst_rank_idx) = packed;
                }

                if constexpr (kL2EpilogueRequiresFullSync)
                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
            }
            } // end hybrid else
        };

        if constexpr (kDynamicSched) {
            scheduler.fetch_expert_recv_count();
            const uint32_t lane_tokens = scheduler.stored_num_tokens_per_expert[0];
            const uint32_t lane_m_blocks = math::ceil_div(lane_tokens, BLOCK_M);
            const uint32_t lane_incl_blocks = math::warp_inclusive_sum(lane_m_blocks, lane_idx);
            const uint32_t lane_excl_blocks = lane_incl_blocks - lane_m_blocks;
            const uint32_t total_m_blocks = __shfl_sync(0xffffffffu, lane_incl_blocks, 31);
            const uint32_t total_l1_tasks = total_m_blocks * kNumL1BlockNs;
            uint32_t dyn_seq = 0u;
            while (true) {
                uint32_t task_id = 0u;
                if (lane_idx == 0) {
                    const uint32_t slot = dyn_seq & (kDynRingSize - 1u);
                    const uint32_t want = dyn_seq + 1u;
                    uint32_t ver = 0u;
                    do {
                        asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];"
                                     : "=r"(ver) : "l"(__cvta_generic_to_shared(&s_dyn_ver[slot])) : "memory");
                    } while (ver != want);
                    task_id = ptx::ld_shared(&s_dyn_task[slot]);
                }
                task_id = __shfl_sync(0xffffffffu, task_id, 0);
                ++dyn_seq;
                if (task_id == kDynEndTask)
                    break;
                const bool is_l2 = task_id >= total_l1_tasks;
                const uint32_t phase_task = is_l2 ? (task_id - total_l1_tasks) : task_id;
                const uint32_t global_m_block = phase_task / kNumL1BlockNs;
                const uint32_t n_block_idx = phase_task % kNumL1BlockNs;
                const bool is_owner = (global_m_block >= lane_excl_blocks) and (global_m_block < lane_incl_blocks);
                const uint32_t local_expert_idx = static_cast<uint32_t>(__ffs(__ballot_sync(0xffffffffu, is_owner)) - 1);
                const uint32_t pool_block_offset = __shfl_sync(0xffffffffu, lane_excl_blocks, local_expert_idx);
                const uint32_t expert_tokens = __shfl_sync(0xffffffffu, lane_tokens, local_expert_idx);
                const uint32_t m_block_idx = global_m_block - pool_block_offset;
                scheduler.current_local_expert_idx = local_expert_idx;
                scheduler.current_num_tokens = expert_tokens;
                scheduler.current_pool_block_offset = pool_block_offset;
                scheduler.m_block_idx = m_block_idx;
                scheduler.n_block_idx = n_block_idx;
                if (!is_l2) {
                    process_math_block(
                        std::integral_constant<sched::BlockPhase, sched::BlockPhase::Linear1>{},
                        local_expert_idx, kNumL1BlockKs, m_block_idx, n_block_idx);
                } else {
                    process_math_block(
                        std::integral_constant<sched::BlockPhase, sched::BlockPhase::Linear2>{},
                        local_expert_idx, kNumL2BlockKs, m_block_idx, n_block_idx);
                }
            }
        } else if constexpr (kSplitPhaseHotPath) {
            sm90_fp8_mega_moe_for_each_block_split(
                scheduler,
                [&](const uint32_t& local_expert_idx,
                    const uint32_t& num_k_blocks,
                    const uint32_t& m_block_idx, const uint32_t& n_block_idx) {
                    process_math_block(
                        std::integral_constant<sched::BlockPhase, sched::BlockPhase::Linear1>{},
                        local_expert_idx, num_k_blocks, m_block_idx, n_block_idx);
                },
                [&](const uint32_t& local_expert_idx,
                    const uint32_t& num_k_blocks,
                    const uint32_t& m_block_idx, const uint32_t& n_block_idx) {
                    process_math_block(
                        std::integral_constant<sched::BlockPhase, sched::BlockPhase::Linear2>{},
                        local_expert_idx, num_k_blocks, m_block_idx, n_block_idx);
                });
        } else {
            scheduler.for_each_block([&](const sched::BlockPhase& block_phase,
                                         const uint32_t& local_expert_idx,
                                         const uint32_t& num_k_blocks,
                                         const uint32_t& m_block_idx, const uint32_t& n_block_idx) {
                process_math_block(block_phase, local_expert_idx, num_k_blocks, m_block_idx, n_block_idx);
            });
        }

        // ---------------- COMBINE ----------------
        // NVLink barrier first: signals remote ranks that this rank's GEMM
        // outputs (NVLink scatter targets) are fully written.
        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumEpilogueThreads,
                             kEpilogueGridSyncIndex, kBeforeCombineReduceBarrierTag>(
            workspace, sym_buffer, sm_idx, epilogue_thread_idx,
            [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); }
        );

        // Sync with dispatch (paired with dispatch's pre-cleanup sync) so that
        // dispatch may now safely clean workspace state.
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        if (epilogue_warp_idx >= kNumCombineWarps)
            return;

        constexpr uint32_t kNumHiddenBytes = kHidden * sizeof(nv_bfloat16);
        constexpr uint32_t kNumElemsPerUint4 = sizeof(uint4) / sizeof(nv_bfloat162);

        constexpr uint32_t kNumChunkSlots = 3;
        constexpr uint32_t kNumMaxRegistersForBuffer = 128;
        constexpr uint32_t kDefaultNumChunks =
            (kNumChunkSlots * kNumCombineWarps * kNumHiddenBytes <= SMEM_BEFORE_BARRIER_SIZE
             and kHidden <= 32 * kNumMaxRegistersForBuffer
             and kNumSMs <= 78u) ? 1 : 2;
        // Flash-style hidden=7168 is 7 * 1024. Splitting combine into 7 chunks
        // keeps each lane's BF16 reduce accumulator much smaller without
        // violating the 32-lane uint4 mapping.
        constexpr uint32_t kSplitMNNumChunks = (kHidden % 7 == 0) ? 7 : (kHidden >= 1024 ? 4 : 1);
        constexpr uint32_t kNumChunks = kSplitMNWarpgroups ? kSplitMNNumChunks : kDefaultNumChunks;
        constexpr uint32_t kNumChunkBytes = kNumHiddenBytes / kNumChunks;
        constexpr uint32_t kNumChunkUint4 = kNumChunkBytes / sizeof(uint4);
        constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / 32;
        DG_STATIC_ASSERT(kHidden % kNumChunks == 0, "Hidden must be divisible by number of chunks");
        DG_STATIC_ASSERT(kNumChunkSlots * kNumCombineWarps * kNumHiddenBytes / kNumChunks <= SMEM_BEFORE_BARRIER_SIZE, "Hidden is too large");
        DG_STATIC_ASSERT(kNumChunkBytes % 16 == 0, "Combine chunk must be TMA-aligned (16 bytes)");
        DG_STATIC_ASSERT(kNumChunkBytes % sizeof(uint4) == 0, "Combine chunk must be divisible by 16 bytes");
        DG_STATIC_ASSERT(kNumChunkUint4 % 32 == 0, "Combine chunk must be a multiple of 32 16-byte elements");
        DG_STATIC_ASSERT(kNumTopk <= 32, "Top-k must fit in a single warp");

        DG_TRAP_ONLY_DEVICE_ASSERT(kNumChunkSlots * kNumCombineWarps * kNumChunkBytes <= static_cast<uint32_t>(
            reinterpret_cast<uint8_t*>(barrier_start_ptr) - smem_buffer));

        const auto combine_load_buffer = utils::PatternVisitor([&](const uint32_t& i) {
            return math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + i * kNumCombineWarps) * kNumChunkBytes);
        });
        const auto combine_store_buffer = math::advance_ptr<uint4>(
            smem_buffer, (epilogue_warp_idx + kNumCombineWarps * 2) * kNumChunkBytes);

        auto combine_load_barriers = utils::PatternVisitor([&](const uint32_t& i) {
            return combine_barriers[i + epilogue_warp_idx * 2];
        });

        uint32_t combine_phase = 0;
        uint32_t load_stage_idx = 0;
        for (uint32_t token_idx = sm_idx * kNumCombineWarps + epilogue_warp_idx;
             token_idx < num_tokens;
             token_idx += kNumSMs * kNumCombineWarps) {
            const int stored_topk_slot_idx = lane_idx < kNumTopk ?
                static_cast<int>(__ldg(input_topk_idx_buffer.get_base_ptr<int64_t>() + token_idx * kNumTopk + lane_idx)) : -1;
            const uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);

            for (uint32_t chunk = 0; chunk < kNumChunks; ++ chunk) {
                const uint32_t chunk_byte_offset = chunk * kNumChunkBytes;

                uint32_t mask = total_mask;
                const auto move_mask_and_load = [&](const uint32_t& i) {
                    if (mask) {
                        const uint32_t slot_idx = __ffs(mask) - 1;
                        mask ^= 1 << slot_idx;
                        // Finish prior reads before the elected lane reuses a load buffer.
                        __syncwarp();
                        if (cute::elect_one_sync()) {
                            const auto src_ptr = math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot_idx)
                                                    .get_data_buffer(token_idx).get_base_ptr(),
                                chunk_byte_offset);
                            ptx::tma_load_1d(combine_load_buffer[i], src_ptr, combine_load_barriers[i], kNumChunkBytes);
                            ptx::mbarrier_arrive_and_set_tx(combine_load_barriers[i], kNumChunkBytes);
                        }
                        return true;
                    }
                    return false;
                };

                bool do_reduce = move_mask_and_load(load_stage_idx);

                float2 reduced[kNumUint4PerLane * kNumElemsPerUint4] = {};
                while (do_reduce) {
                    do_reduce = move_mask_and_load(load_stage_idx ^ 1);
                    combine_load_barriers[load_stage_idx]->wait(combine_phase);
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                        const auto uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
                        const auto bf16_values = reinterpret_cast<const nv_bfloat162*>(&uint4_values);
                        #pragma unroll
                        for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                            ptx::accumulate(reduced[j * kNumElemsPerUint4 + l], bf16_values[l]);
                    }
                    combine_phase ^= load_stage_idx;
                    load_stage_idx ^= 1;
                }

                #pragma unroll
                for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                    uint4 casted;
                    auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                    #pragma unroll
                    for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                        casted_bf16[l] = __float22bfloat162_rn(reduced[j * kNumElemsPerUint4 + l]);

                    if (j == 0) {
                        ptx::tma_store_wait<0>();
                        __syncwarp();
                    }
                    ptx::st_shared(combine_store_buffer + j * 32 + lane_idx,
                                   casted.x, casted.y, casted.z, casted.w);
                }
                __syncwarp();

                if (cute::elect_one_sync()) {
                    cute::tma_store_fence();
                    ptx::tma_store_1d(
                        math::advance_ptr(y, static_cast<uint64_t>(token_idx) * kNumHiddenBytes + chunk_byte_offset),
                        combine_store_buffer, kNumChunkBytes);
                    cute::tma_store_arrive();
                }
                __syncwarp();
            }
        }
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        DG_TRAP_ONLY_DEVICE_ASSERT(false and "This kernel only supports sm_90");
#endif
}

} // namespace fastllm_tile_sg

#pragma clang diagnostic pop
