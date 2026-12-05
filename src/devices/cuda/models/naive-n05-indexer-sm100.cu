// Blackwell Indexer: FP8 UMMA, four-stage paged TMA and two accumulator stages.
// Inspired by the UMMA/TMA and paired FP32 epilogue in NaiveSglang naive_ops_lib.
// Reads existing standalone FP8 or BF16-plus-FP8 KV rows without repacking.
// K and scales share each pipeline stage; rebound bases use cp.async fallback.
#include "naive-n05-indexer-sm100.cuh"
#include "naive-n05-prefill-set.cuh"
#include <cuda.h>
#include <cute/arch/mma_sm100_umma.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/arch/copy_sm100.hpp>
#include <cub/block/block_scan.cuh>
#include <algorithm>
#include <atomic>
#include <map>
#include <type_traits>
namespace naive_indexer_sm100 {
// A verify CTA shares one KV binding across four queries. Only the length,
// query, weights index and destinations vary within the group.
struct VerifyKey {
    FastllmNaiveKV key;
    const void *const *cache;
    int stride;
};
struct VerifyQuery {
    const int *live;
    __nv_bfloat16 *query;
    float *scale;
    unsigned *scores;
    int sequence;
    __device__ int Count() const { return *live; }
};
template<int Queries> struct ScoreRows {
    VerifyQuery rows[VerifyLimit];
    VerifyKey owners[VerifyLimit / Queries];
    __device__ VerifyKey Key(int owner) const { return owners[owner]; }
    void Bind(const Row *source, int count) {
        for (int i = 0; i < count; ++i) {
            const auto &r = source[i];
            rows[i] = {r.live, r.query, r.scale, r.scores, r.sequence};
            if (i % Queries == 0) owners[i / Queries] = {r.key, r.cache, r.stride};
        }
    }
};
template<> struct ScoreRows<1> {
    Row rows[BatchLimit];
    __device__ Row Key(int owner) const { return rows[owner]; }
    void Bind(const Row *source, int count) { std::copy_n(source, count, rows); }
};
template<int Queries> struct TmaBatch {
    ScoreRows<Queries> bindings;
    CUtensorMap map, scaleMap;
    const void *base;
    int rowBytes;
    bool scaled;
};
static_assert(sizeof(TmaBatch<VerifyQueries>) + 128 <= 32764);
static_assert(sizeof(TmaBatch<WideVerifyQueries>) + 128 <= 32764);
__device__ unsigned address(const void *p) { return unsigned(__cvta_generic_to_shared(p)); }
__device__ uint64_t descriptor(void *p) {
    cute::UMMA::SmemDescriptor d{};
    d.version_ = 1;
    d.layout_type_ = uint8_t(cute::UMMA::LayoutType::SWIZZLE_128B);
    d.start_address_ = address(p) >> 4;
    d.stride_byte_offset_ = 1024 >> 4;
    return d;
}
using naive_topk::OrderedScoreBits;
__device__ void LoadVector(void *dst, const void *src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address(dst)), "l"(src),
                 "r"(valid ? 16 : 0)
                 : "memory");
}
template<class Key> __device__ void load_tma(const Key &r, int first, unsigned char *out, const CUtensorMap *map,
                         const CUtensorMap *scaleMap, void *scales, uint64_t *barrier) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    if (threadIdx.x == 0) {
        int physical = r.key.PhysicalRow(first);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(address(barrier)),
                     "r"(r.key.scaledIndexer ? 18432 : 16384)
                     : "memory");
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, "
                     "{%2, %3}], [%4];" ::"r"(address(out)),
                     "l"(map), "r"(0), "r"(physical), "r"(address(barrier))
                     : "memory");
        if (r.key.scaledIndexer)
            asm volatile(
                "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, "
                "{%2, %3}], [%4];" ::"r"(address(scales)),
                "l"(scaleMap), "r"(0), "r"(physical), "r"(address(barrier))
                : "memory");
    }
#endif
}

__device__ void wait_bar(uint64_t *p, int phase) {
    asm volatile(
        "{ .reg .pred p; wait: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra wait; }" ::"r"(
            address(p)),
        "r"(phase)
        : "memory");
}
__device__ void arrive_bar(uint64_t *p) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(address(p)) : "memory");
}
struct VerifyStripe { int owner, offset, stride; };

template <int Stages = 4, int Outputs = 2, int Queries = 1>
__global__ __launch_bounds__(256, 2) void Pipeline(const __nv_bfloat16 *weights,
                                                   const __grid_constant__ TmaBatch<Queries> batch,
                                                   const VerifyStripe *schedule = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    VerifyStripe stripe{int(blockIdx.y), int(blockIdx.x), int(gridDim.x)};
    if constexpr (Queries > 1) {
        stripe = schedule[blockIdx.x];
        if (stripe.owner < 0) return;
    }
    const auto *rows = batch.bindings.rows + stripe.owner * Queries;
    auto r = batch.bindings.Key(stripe.owner);
    r.key.Bind(r.cache);
    const int begin = stripe.offset * 128, step = stripe.stride * 128;
    int lengths[Queries], end = 0;
#pragma unroll
    for (int j = 0; j < Queries; ++j) {
        lengths[j] = rows[j].Count();
        end = max(end, lengths[j]);
    }
    if (begin >= end) return;
    const int tiles = (end - begin + step - 1) / step, t = threadIdx.x, warp = t / 32, lane = t % 32;
    // 128-byte swizzle repeats every 1 KiB. Align both staging areas so TMA
    // and the cp.async fallback use the same relative XOR permutation.
    __shared__ __align__(1024) unsigned char q[Queries * 16 * 128];
    extern __shared__ __align__(1024) unsigned char data[];
    auto k = reinterpret_cast<unsigned char(*)[128 * 128]>(data);
    // Stage the padded scale tail too: wide KV rows otherwise cause one
    // scattered global load per key in the epilogue.
    __shared__ __align__(128) unsigned char keyScales[Stages][128][16];
    __shared__ __align__(8) float w[Queries][16];
    __shared__ uint32_t tmem;
    __shared__ uint64_t fullK[Stages], emptyK[Stages], fullC[Outputs], emptyC[Outputs];
    bool tma = r.key.base == batch.base && r.key.scaledIndexer == batch.scaled &&
               r.stride * (r.key.fp8 ? 1 : 2) == batch.rowBytes && r.key.pages && r.key.pageLen % 128 == 0 &&
               r.key.offset == 0;
    if (warp == 0) {
        cute::TMEM::Allocator1Sm a;
        a.allocate(Outputs * Queries * 16, &tmem);
        a.release_allocation_lock();
    }
    if (t == 0) {
        for (int i = 0; i < Stages; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(address(&fullK[i])),
                         "r"(tma ? 1 : 32));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(address(&emptyK[i])));
            arrive_bar(&emptyK[i]);
        }
        for (int i = 0; i < Outputs; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(address(&fullC[i])));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(address(&emptyC[i])));
            arrive_bar(&emptyC[i]);
        }
    }
    if constexpr (Queries > 1) {
        for (int i = t; i < Queries * 16 * 8; i += 256) {
            const int row = i / 8, col = i % 8;
            const auto *packed = reinterpret_cast<const uint4 *>(rows[row / 16].query);
            reinterpret_cast<uint4 *>(q)[row * 8 + (col ^ (row & 7))] =
                lengths[row / 16] > 0 ? packed[(row % 16) * 8 + col] : make_uint4(0, 0, 0, 0);
        }
    } else {
        for (int i = t; i < 16 * 128; i += 256) {
            const int row = i / 128, col = i % 128;
            q[row * 128 + (col ^ ((row & 7) * 16))] =
                __nv_cvt_float_to_fp8(float(rows[0].query[i]), __NV_SATFINITE, __NV_E4M3);
        }
    }
    if (t < Queries * 16) {
        const auto &query = rows[t / 16];
        w[t / 16][t % 16] = Queries == 1 || lengths[t / 16] > 0
            ? query.scale[t % 16] * float(weights[query.sequence * 16 + t % 16]) : 0.f;
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (warp == 0) {
        for (int i = 0; i < tiles; ++i) {
            int stage = i % Stages, first = begin + i * step;
            if (lane == 0) wait_bar(&emptyK[stage], (i / Stages) & 1);
            __syncwarp();
            if (tma)
                load_tma(r, first, k[stage], &batch.map, &batch.scaleMap, keyScales[stage], &fullK[stage]);
            else {
                for (int item = lane; item < 128 * 8; item += 32) {
                    int row = item / 8, col = item % 8 * 16;
                    auto src = r.key.IndexRow(min(first + row, end - 1), r.stride);
                    LoadVector(k[stage] + row * 128 + (col ^ ((row & 7) * 16)), (const char *)src.data + col,
                               first + row < end);
                    if ((item / 32) % 8 == 7) asm volatile("cp.async.commit_group;" ::: "memory");
                }
                if (r.key.scaledIndexer)
                    for (int row = lane; row < 128; row += 32) {
                        auto src = r.key.IndexRow(min(first + row, end - 1), r.stride);
                        LoadVector(keyScales[stage][row], (const char *)src.data + 128, first + row < end);
                    }
                asm volatile("cp.async.commit_group;" ::: "memory");
                asm volatile("cp.async.wait_all;" ::: "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                arrive_bar(&fullK[stage]);
            }
        }
    } else if (warp == 1) {
        const uint64_t id =
            cute::UMMA::make_runtime_instr_desc<cutlass::float_e4m3_t, cutlass::float_e4m3_t, float, 128, Queries * 16,
                                                cute::UMMA::Major::K, cute::UMMA::Major::K>();
        auto qdesc = descriptor(q);
        for (int i = 0; i < tiles; ++i) {
            int stage = i % Stages, out = i % Outputs;
            if (lane == 0) {
                wait_bar(&fullK[stage], (i / Stages) & 1);
                wait_bar(&emptyC[out], (i / Outputs) & 1);
            }
            __syncwarp();
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            auto kd = descriptor(k[stage]);
#pragma unroll
            for (int d = 0; d < 128; d += 32)
                cute::SM100_MMA_F8F6F4_SS::fma(kd + d / 16, qdesc + d / 16, tmem + out * Queries * 16, d != 0, id);
            if (lane == 0) {
                asm volatile(
                    "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(
                        address(&fullC[out]))
                    : "memory");
            }
        }
    } else if (warp >= 4) {
        const int row = t - 128;
        for (int i = 0; i < tiles; ++i) {
            int out = i % Outputs, first = begin + i * step;

            wait_bar(&fullC[out], (i / Outputs) & 1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            float ks = r.key.scaledIndexer ? *(float *)keyScales[i % Stages][row] : 1.f;
#pragma unroll
            for (int j = 0; j < Queries; ++j) {
                uint32_t v[16];
                cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b16x::copy(
                    tmem + (out * Queries + j) * 16 + ((row / 32) << 21),
                    v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]);
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                if (j == Queries - 1) {
                    asm volatile("bar.sync 1, 128;" ::: "memory");
                    // Release K only after all scale reads and TMEM loads have completed.
                    if (row == 0) {
                        arrive_bar(&emptyC[out]);
                        arrive_bar(&emptyK[i % Stages]);
                    }
                }
                const auto *headWeights = reinterpret_cast<const uint64_t *>(w[j]);
                uint64_t values[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    uint64_t x = uint64_t(v[h * 2]) | (uint64_t(v[h * 2 + 1]) << 32),
                             abs = x & 0x7fffffff7fffffffull;
                    asm volatile("add.f32x2 %0, %1, %2;" : "=l"(values[h]) : "l"(x), "l"(abs));
                    asm volatile("mul.f32x2 %0, %1, %2;" : "=l"(values[h]) : "l"(values[h]), "l"(headWeights[h]));
                }
#pragma unroll
                for (int d = 4; d; d /= 2)
#pragma unroll
                    for (int h = 0; h < d; ++h)
                        asm volatile("add.f32x2 %0, %1, %2;"
                                     : "=l"(values[h])
                                     : "l"(values[h]), "l"(values[h + d]));
                float sum =
                    (__uint_as_float(uint32_t(values[0])) + __uint_as_float(uint32_t(values[0] >> 32))) * 0.5f;
                if (first + row < lengths[j]) rows[j].scores[first + row] = OrderedScoreBits(sum * ks);
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        cute::TMEM::Allocator1Sm a;
        a.free(tmem, Outputs * Queries * 16);
    }
#endif
}

// Dual-epilogue Blackwell verifier pipeline for unscaled FP8 KV caches:
// warp 0 = TMA/cp.async, warp 1 = UMMA with immediate emptyK release,
// warps 4..7 = even output tiles, warps 8..11 = odd output tiles.
// Overlaps SM100_TMEM_LOAD_32dp32b32x with fmaxf + fma.rn.f32x2 reduction and
// optionally emits 8-key block maxima for exact single-kernel hierarchical Top-K.
template <int Stages = 4, int Outputs = 2, int Queries = 8, bool EmitTileMax = false>
__global__ __launch_bounds__(384, 2) void PipelineDualEpi(const __nv_bfloat16 *weights,
                                                          const __grid_constant__ TmaBatch<Queries> batch,
                                                          const VerifyStripe *schedule,
                                                          unsigned *tileMaxBase, int tileMaxRowStride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    static_assert(Queries >= 2 && (Queries % 2) == 0 && Outputs == 2);
    VerifyStripe stripe = schedule[blockIdx.x];
    if (stripe.owner < 0) return;
    const auto *rows = batch.bindings.rows + stripe.owner * Queries;
    auto r = batch.bindings.Key(stripe.owner);
    r.key.Bind(r.cache);
    const int begin = stripe.offset * 128, step = stripe.stride * 128;
    int lengths[Queries], end = 0;
#pragma unroll
    for (int j = 0; j < Queries; ++j) {
        lengths[j] = rows[j].Count();
        end = max(end, lengths[j]);
    }
    if (begin >= end) return;
    const int tiles = (end - begin + step - 1) / step, t = threadIdx.x, warp = t / 32, lane = t % 32;
    __shared__ __align__(1024) unsigned char q[Queries * 16 * 128];
    extern __shared__ __align__(1024) unsigned char data[];
    auto k = reinterpret_cast<unsigned char(*)[128 * 128]>(data);
    __shared__ __align__(8) float w[Queries][16];
    __shared__ uint32_t tmem;
    __shared__ uint64_t fullK[Stages], emptyK[Stages], fullC[Outputs], emptyC[Outputs];
    const bool tma = r.key.base == batch.base && r.key.scaledIndexer == batch.scaled &&
                     r.stride * (r.key.fp8 ? 1 : 2) == batch.rowBytes && r.key.pages && r.key.pageLen % 128 == 0 &&
                     r.key.offset == 0;
    if (warp == 0) {
        cute::TMEM::Allocator1Sm a;
        a.allocate(Outputs * Queries * 16, &tmem);
        a.release_allocation_lock();
    }
    if (t == 0) {
        for (int i = 0; i < Stages; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(address(&fullK[i])),
                         "r"(tma ? 1 : 32));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(address(&emptyK[i])));
            arrive_bar(&emptyK[i]);
        }
        for (int i = 0; i < Outputs; ++i) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(address(&fullC[i])));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(address(&emptyC[i])));
            arrive_bar(&emptyC[i]);
        }
    }
    for (int i = t; i < Queries * 16 * 8; i += 384) {
        const int row = i / 8, col = i % 8;
        const auto *packed = reinterpret_cast<const uint4 *>(rows[row / 16].query);
        reinterpret_cast<uint4 *>(q)[row * 8 + (col ^ (row & 7))] =
            lengths[row / 16] > 0 ? packed[(row % 16) * 8 + col] : make_uint4(0, 0, 0, 0);
    }
    if (t < Queries * 16) {
        const auto &query = rows[t / 16];
        w[t / 16][t % 16] = lengths[t / 16] > 0 ? query.scale[t % 16] * float(weights[query.sequence * 16 + t % 16]) : 0.f;
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (warp == 0) {
        for (int i = 0; i < tiles; ++i) {
            int stage = i % Stages, first = begin + i * step;
            if (lane == 0) wait_bar(&emptyK[stage], (i / Stages) & 1);
            __syncwarp();
            if (tma) {
                if (threadIdx.x == 0) {
                    int physical = r.key.PhysicalRow(first);
                    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16384;" ::"r"(address(&fullK[stage])) : "memory");
                    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                        ::"r"(address(k[stage])), "l"(&batch.map), "r"(0), "r"(physical), "r"(address(&fullK[stage])) : "memory");
                }
            } else {
                for (int item = lane; item < 128 * 8; item += 32) {
                    int row = item / 8, col = item % 8 * 16;
                    auto src = r.key.IndexRow(min(first + row, end - 1), r.stride);
                    LoadVector(k[stage] + row * 128 + (col ^ ((row & 7) * 16)), (const char *)src.data + col,
                               first + row < end);
                    if ((item / 32) % 8 == 7) asm volatile("cp.async.commit_group;" ::: "memory");
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
                asm volatile("cp.async.wait_all;" ::: "memory");
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                arrive_bar(&fullK[stage]);
            }
        }
    } else if (warp == 1) {
        const uint64_t id = cute::UMMA::make_runtime_instr_desc<cutlass::float_e4m3_t, cutlass::float_e4m3_t, float, 128, Queries * 16,
                                                                 cute::UMMA::Major::K, cute::UMMA::Major::K>();
        auto qdesc = descriptor(q);
        for (int i = 0; i < tiles; ++i) {
            int stage = i % Stages, out = i % Outputs;
            if (lane == 0) {
                wait_bar(&fullK[stage], (i / Stages) & 1);
                wait_bar(&emptyC[out], (i / Outputs) & 1);
            }
            __syncwarp();
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            auto kd = descriptor(k[stage]);
#pragma unroll
            for (int d = 0; d < 128; d += 32)
                cute::SM100_MMA_F8F6F4_SS::fma(kd + d / 16, qdesc + d / 16, tmem + out * Queries * 16, d != 0, id);
            if (lane == 0) {
                asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(address(&fullC[out])) : "memory");
                asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(address(&emptyK[stage])) : "memory");
            }
        }
    } else if (warp >= 4) {
        const int wg = (warp - 4) / 4;
        const int row = (t - 128) & 127;
        const int wgWarp = row >> 5;
        auto evalQuery = [&](int j, const uint32_t *v, int first, unsigned &regTM) {
            const auto *headWeights = reinterpret_cast<const uint64_t *>(w[j]);
            uint64_t acc0 = 0, acc1 = 0;
#pragma unroll
            for (int h = 0; h < 8; h += 2) {
                float f0 = fmaxf(__uint_as_float(v[h * 2]), 0.f);
                float f1 = fmaxf(__uint_as_float(v[h * 2 + 1]), 0.f);
                uint64_t r0;
                asm("mov.b64 %0, {%1, %2};" : "=l"(r0) : "f"(f0), "f"(f1));
                if (h == 0) asm volatile("mul.f32x2 %0, %1, %2;" : "=l"(acc0) : "l"(r0), "l"(headWeights[0]));
                else asm volatile("fma.rn.f32x2 %0, %1, %2, %0;" : "+l"(acc0) : "l"(r0), "l"(headWeights[h]));
                float f2 = fmaxf(__uint_as_float(v[(h + 1) * 2]), 0.f);
                float f3 = fmaxf(__uint_as_float(v[(h + 1) * 2 + 1]), 0.f);
                uint64_t r1;
                asm("mov.b64 %0, {%1, %2};" : "=l"(r1) : "f"(f2), "f"(f3));
                if (h == 0) asm volatile("mul.f32x2 %0, %1, %2;" : "=l"(acc1) : "l"(r1), "l"(headWeights[1]));
                else asm volatile("fma.rn.f32x2 %0, %1, %2, %0;" : "+l"(acc1) : "l"(r1), "l"(headWeights[h + 1]));
            }
            asm volatile("add.f32x2 %0, %0, %1;" : "+l"(acc0) : "l"(acc1));
            float sum = __uint_as_float(uint32_t(acc0)) + __uint_as_float(uint32_t(acc0 >> 32));
            const bool valid = first + row < lengths[j];
            const unsigned bits = valid ? OrderedScoreBits(sum) : 0u;
            if (valid) rows[j].scores[first + row] = bits;
            if constexpr (EmitTileMax) {
                unsigned bm = bits;
                bm = max(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
                bm = max(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
                bm = max(bm, __shfl_xor_sync(0xffffffffu, bm, 4));
                const unsigned g = __shfl_sync(0xffffffffu, bm, (lane & 3) * 8);
                if ((lane >> 2) == j) regTM = g;
            }
        };
        for (int i = wg, iter = 0; i < tiles; i += 2, ++iter) {
            const int first = begin + i * step;
            wait_bar(&fullC[wg], iter & 1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            unsigned regTM = 0u;
            uint32_t v[32];
            cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b32x::copy(
                tmem + (wg * Queries + 0) * 16 + ((row / 32) << 21),
                v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7],v[8],v[9],v[10],v[11],v[12],v[13],v[14],v[15],
                v[16],v[17],v[18],v[19],v[20],v[21],v[22],v[23],v[24],v[25],v[26],v[27],v[28],v[29],v[30],v[31]);
#pragma unroll
            for (int j = 0; j < Queries; j += 2) {
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                uint32_t vn[32];
                if (j + 2 < Queries) {
                    cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b32x::copy(
                        tmem + (wg * Queries + j + 2) * 16 + ((row / 32) << 21),
                        vn[0],vn[1],vn[2],vn[3],vn[4],vn[5],vn[6],vn[7],vn[8],vn[9],vn[10],vn[11],vn[12],vn[13],vn[14],vn[15],
                        vn[16],vn[17],vn[18],vn[19],vn[20],vn[21],vn[22],vn[23],vn[24],vn[25],vn[26],vn[27],vn[28],vn[29],vn[30],vn[31]);
                } else {
                    if (wg == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
                    else asm volatile("bar.sync 2, 128;" ::: "memory");
                    if (row == 0) arrive_bar(&emptyC[wg]);
                }
                evalQuery(j, v, first, regTM);
                evalQuery(j + 1, v + 16, first, regTM);
                if (j + 2 < Queries) {
#pragma unroll
                    for (int qk = 0; qk < 32; ++qk) v[qk] = vn[qk];
                }
            }
            if constexpr (EmitTileMax) {
                // Four lanes per query write the maxima for this warp's 32 keys.
                if (lane < Queries * 4) {
                    const int qIdx = lane >> 2, bSub = lane & 3;
                    if (first + wgWarp * 32 + (bSub << 3) < lengths[qIdx])
                        tileMaxBase[size_t(stripe.owner * Queries + qIdx) * tileMaxRowStride + (first >> 3) + wgWarp * 4 + bSub] = regTM;
                }
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
        cute::TMEM::Allocator1Sm a;
        a.free(tmem, Outputs * Queries * 16);
    }
#endif
}

// Pack Q into E4M3 once per head. Its scale is the same as the BF16-expanded
// quantizer used by the fallback. Eight warps handle eight independent heads.
__device__ void PackHead(const __nv_bfloat16 *src, unsigned *packed, float *scales, int head) {
    const int lane = threadIdx.x % 32;
    union { uint2 vector; __nv_bfloat16 values[4]; } v;
    v.vector = reinterpret_cast<const uint2 *>(src)[size_t(head) * 32 + lane];
    float maximum = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) maximum = fmaxf(maximum, fabsf(float(v.values[i])));
    #pragma unroll
    for (int delta = 16; delta; delta /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
    const float scale = fmaxf(maximum, 1.e-4f) / 448.f;
    unsigned word = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float value = fmaxf(-448.f, fminf(448.f, float(v.values[i]) / scale));
        word |= unsigned(__nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3)) << (i * 8);
    }
    packed[size_t(head) * 32 + lane] = word;
    if (!lane) scales[head] = scale;
}

__global__ void PackPrefillQueries(const __nv_bfloat16 *src, unsigned *packed, float *scales, int heads) {
    const int head = blockIdx.x * 8 + threadIdx.x / 32;
    if (head < heads) PackHead(src, packed, scales, head);
}

// The first CTA shares this launch with Q packing. It partitions key tiles
// using current device lengths, including graph replays with different requests.
template<int Queries>
__global__ void PrepareVerify(const __grid_constant__ TmaBatch<Queries> batch,
                              const __nv_bfloat16 *input, int owners, int blocks,
                              VerifyStripe *schedule) {
    if (blockIdx.y) {
        const auto &r = batch.bindings.rows[blockIdx.y - 1];
        if (*r.live > 0) PackHead(input + size_t(r.sequence) * 16 * 128, reinterpret_cast<unsigned *>(r.query),
                                   r.scale, blockIdx.x * 8 + threadIdx.x / 32);
        return;
    }
    if (blockIdx.x) return;
    const int t = threadIdx.x;
    int tiles = 0;
    if (t < owners) {
        for (int j = 0; j < Queries; ++j) tiles = max(tiles, batch.bindings.rows[t * Queries + j].Count());
        tiles = (tiles + 127) / 128;
    }
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage storage;
    int before, total;
    Scan(storage).ExclusiveSum(tiles, before, total);
    __syncthreads();
    int liveBefore, liveTotal;
    Scan(storage).ExclusiveSum((t < owners && tiles > 0) ? 1 : 0, liveBefore, liveTotal);
    if (total <= 0 || liveTotal <= 0) {
        for (int i = t; i < blocks; i += blockDim.x) schedule[i] = {-1, 0, 1};
        return;
    }
    // Avoid oversplitting short contexts (e.g. 8K x 40 = 2560 live tiles) across 2 waves,
    // while giving long contexts (115K-1M) all available stripes to eliminate tail skew.
    const int maxUseful = min(blocks, total);
    const int activeBlocks = (total <= 4096 && blocks > 2 * owners)
        ? min(maxUseful, max(liveTotal, blocks / 2))
        : maxUseful;
    for (int i = activeBlocks + t; i < blocks; i += blockDim.x) schedule[i] = {-1, 0, 1};
    if (t < owners && tiles > 0) {
        // Give every live owner at least one stripe and distribute all remaining
        // stripes strictly proportional to tile count; empty padding slots get none.
        const int extra = activeBlocks - liveTotal;
        const int first = liveBefore + int((int64_t(before) * extra) / total);
        const int end = liveBefore + 1 + int((int64_t(before + tiles) * extra) / total);
        for (int i = first; i < end; ++i) schedule[i] = {t, i - first, end - first};
    }
}

static bool EncodeIndexerMaps(const void *data, size_t rowBytes, bool scaled,
                              CUtensorMap &map, CUtensorMap &scaleMap) {
    cuuint64_t shape[] = {128, 2147483647}, strides[] = {(cuuint64_t)rowBytes};
    cuuint32_t box[] = {128, 128}, steps[] = {1, 1};
    void *base = (char *)data + rowBytes - (scaled ? 144 : 128);
    if (cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, shape, strides, box, steps,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                               CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return false;
    shape[0] = 16;
    box[0] = 16;
    if (scaled && cuTensorMapEncodeTiled(&scaleMap, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, (char *)base + 128,
                                         shape, strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                         CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                         CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return false;
    return true;
}

struct PackedPrefillKeys {
    const unsigned char *keys;
    const float *scales;
};
struct PagedPrefillKeys {
    FastllmNaiveKV key;
    CUtensorMap map, scaleMap;
};

__global__ void GatherPrefillIndexKeys(FastllmNaiveKV cache, int stride, int first, int count, uint4 *packed, float *scales) {
    const int row = blockIdx.x * 16 + threadIdx.x / 8, lane = threadIdx.x % 8;
    if (row >= count) return;
    const auto *src = static_cast<const uint4 *>(cache.IndexRow(first + row, stride).data);
    packed[size_t(row) * 8 + lane] = src[lane];
    if (cache.scaledIndexer && lane == 0) scales[row] = cache.IndexScale(first + row, stride);
}

constexpr int SampleKeys = 2048;
__global__ void GatherSampleKeys(FastllmNaiveKV cache, int stride, int length, uint4 *packed, float *scales) {
    int row = blockIdx.x * 16 + threadIdx.x / 8, lane = threadIdx.x % 8;
    int col = int(int64_t(row) * length / SampleKeys);
    packed[row * 8 + lane] = static_cast<const uint4 *>(cache.IndexRow(col, stride).data)[lane];
    if (cache.scaledIndexer && !lane) scales[row] = cache.IndexScale(col, stride);
}

// Eight groups of 16 query heads form the N dimension of one 128 x 128
// UMMA. Each CTA reuses that Q tile across up to eight consecutive K tiles.
constexpr int PrefillQueries = 8, PrefillKeys = 128, PrefillTiles = 8;
template<class KeyInput>
__global__ __launch_bounds__(128) void PrefillScores(const unsigned char *queries, const float *queryScales,
        const __nv_bfloat16 *weights, const __grid_constant__ KeyInput input, float *scores,
        int rows, int cols, int past, int keyOffset, int keyCount) {
    const int t = threadIdx.x, firstQ = PrefillQueries * blockIdx.y;
    const int firstK = PrefillKeys * PrefillTiles * blockIdx.x;
    const int end = min(keyCount, past + min(rows, firstQ + PrefillQueries) - keyOffset);
    const int liveTiles = min(PrefillTiles, (max(0, end - firstK) + PrefillKeys - 1) / PrefillKeys);
    // Dense scores include the masked suffix after the causal prefix.
    for (int n = liveTiles; n < PrefillTiles; ++n) {
        const int col = firstK + n * PrefillKeys + t;
        if (col >= keyCount) break;
        #pragma unroll
        for (int i = 0; i < PrefillQueries; ++i)
            if (firstQ + i < rows) scores[size_t(firstQ + i) * cols + keyOffset + col] = -INFINITY;
    }
    if (!liveTiles) return;
    constexpr bool paged = std::is_same_v<KeyInput, PagedPrefillKeys>;
    __shared__ __align__(1024) unsigned char q[128 * 128], packedK[paged ? 1 : 128 * 128];
    extern __shared__ __align__(1024) unsigned char pageTile[];
    auto *k = paged ? pageTile : packedK;
    __shared__ uint64_t keyReady;
    __shared__ __align__(16) float factors[128];
    __shared__ uint64_t barrier;
    __shared__ uint32_t tmem;
    if (t < 32) {
        cute::TMEM::Allocator1Sm allocator;
        allocator.allocate(128, &tmem);
        allocator.release_allocation_lock();
    }
    if (!t) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(address(&barrier)));
    if constexpr (paged) {
        if (!t) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(address(&keyReady)));
    }
    const size_t head = size_t(firstQ) * 16 + t;
    // Per-head activation scales are nonnegative, so they can be folded
    // into the weight before the paired FP32 dot-product reduction.
    factors[t] = firstQ + t / 16 < rows ? float(weights[head]) * queryScales[head] : 0.f;
    for (int j = t; j < 128 * 8; j += 128) {
        const int h = j / 8, offset = j % 8 * 16, row = firstQ + h / 16;
        LoadVector(q + h * 128 + (offset ^ ((h & 7) * 16)),
            queries + (size_t(min(rows - 1, row)) * 16 + h % 16) * 128 + offset, row < rows);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    const uint64_t instruction = cute::UMMA::make_runtime_instr_desc<cutlass::float_e4m3_t,
        cutlass::float_e4m3_t, float, 128, 128, cute::UMMA::Major::K, cute::UMMA::Major::K>();
    if constexpr (paged) {
        asm volatile("cp.async.wait_all; fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
    }
    for (int tile = 0; tile < liveTiles; ++tile) {
        const int first = firstK + tile * PrefillKeys;
        if constexpr (paged) {
            load_tma(input, first, k, &input.map, &input.scaleMap, k + 16384, &keyReady);
            wait_bar(&keyReady, tile & 1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        } else {
            for (int j = t; j < 128 * 8; j += 128) {
                const int h = j / 8, offset = j % 8 * 16;
                LoadVector(k + h * 128 + (offset ^ ((h & 7) * 16)),
                    input.keys + size_t(min(first + h, keyCount - 1)) * 128 + offset, first + h < keyCount);
            }
            asm volatile("cp.async.commit_group; cp.async.wait_all; fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
        }
        if (t < 32) {
            const auto kd = descriptor(k), qd = descriptor(q);
            #pragma unroll
            for (int d = 0; d < 128; d += 32)
                cute::SM100_MMA_F8F6F4_SS::fma(kd + d / 16, qd + d / 16, tmem, d != 0, instruction);
            if (!t) asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                :: "r"(address(&barrier)) : "memory");
        }
        wait_bar(&barrier, tile & 1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const int col = first + t;
        float ks = 1.f;
        if constexpr (paged) {
            if (input.key.scaledIndexer) ks = reinterpret_cast<const float *>(k + 16384)[4 * t];
        } else if (input.scales && col < keyCount) {
            ks = input.scales[col];
        }
        #pragma unroll
        for (int i = 0; i < PrefillQueries; ++i) {
            uint32_t v[16];
            cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b16x::copy(tmem + i * 16 + ((t / 32) << 21),
                v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            uint64_t sum2 = 0;
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                uint32_t lo = __float_as_uint(fmaxf(__uint_as_float(v[2 * h]), 0.f));
                uint32_t hi = __float_as_uint(fmaxf(__uint_as_float(v[2 * h + 1]), 0.f));
                uint64_t values = (uint64_t(hi) << 32) | lo;
                uint64_t factors2 = reinterpret_cast<const uint64_t *>(factors + i * 16)[h];
                asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(sum2) : "l"(values), "l"(factors2), "l"(sum2));
            }
            float sum = __uint_as_float(uint32_t(sum2)) + __uint_as_float(uint32_t(sum2 >> 32));
            int row = firstQ + i;
            float value = sum * ks;
            if (row < rows && col < keyCount)
                scores[size_t(row) * cols + keyOffset + col] =
                    keyOffset + col <= past + row ? value : -INFINITY;
        }
        __syncthreads();
    }
    if (t < 32) {
        cute::TMEM::Allocator1Sm allocator;
        allocator.free(tmem, 128);
    }
}

template<int Queries>
bool Score(const Row *rows, int count, int capacity, const __nv_bfloat16 *weights, cudaStream_t stream,
           const __nv_bfloat16 *input = nullptr, void *scratch = nullptr, size_t scratchBytes = 0,
           unsigned *tileMax = nullptr, int tileMaxStride = 0, bool *wroteTileMax = nullptr) {
    if (wroteTileMax) *wroteTileMax = false;
    constexpr int limit = Queries == 1 ? BatchLimit : VerifyLimit;
    constexpr int minCount = Queries > 1 ? Queries : 32;
    constexpr int minCapacity = Queries > 1 ? 2049 : 4096;
    if (!rows || !weights || count < minCount || count > limit || count % Queries || capacity < minCapacity) return false;
    for (int i = 0; i < count; ++i) {
        const auto &r = rows[i];
        const int rowBytes = r.stride * (r.key.fp8 ? 1 : 2);
        if ((!r.key.scaledIndexer && !r.key.fp8) || r.key.fp4 || r.key.offset || !r.key.pages ||
            r.key.pageLen <= 0 || r.key.pageLen % 128 || !r.key.base || !r.live || !r.query || !r.scale || !r.scores ||
            rowBytes < (r.key.scaledIndexer ? 144 : 128) || rowBytes % 16 || (uintptr_t)r.key.base % 16)
            return false;
    }
    constexpr int shared = 4 * 128 * 128;
    struct Support {
        bool ok;
        bool dualOk;
        int sms;
        const void *base = nullptr;
        int rowBytes = 0;
        bool scaled = false;
        CUtensorMap map{}, scaleMap{};
    };
    static thread_local std::map<int, Support> devices;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    auto entry = devices.find(device);
    if (entry == devices.end()) {
        cudaDeviceProp prop{};
        cudaFuncAttributes attr{};
        bool ok = cudaGetDeviceProperties(&prop, device) == cudaSuccess && prop.major == 10 &&
                  (prop.minor == 0 || prop.minor == 3) &&
                  cudaFuncGetAttributes(&attr, Pipeline<4, 2, Queries>) == cudaSuccess && attr.binaryVersion >= 100 &&
                  cudaFuncSetAttribute(Pipeline<4, 2, Queries>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared) ==
                      cudaSuccess;
        bool dualOk = false;
        if constexpr (Queries > 1) {
            if (ok) {
                cudaFuncAttributes da0{}, da1{};
                dualOk = cudaFuncGetAttributes(&da0, PipelineDualEpi<4, 2, Queries, false>) == cudaSuccess && da0.binaryVersion >= 100 &&
                         cudaFuncGetAttributes(&da1, PipelineDualEpi<4, 2, Queries, true>) == cudaSuccess && da1.binaryVersion >= 100 &&
                         cudaFuncSetAttribute(PipelineDualEpi<4, 2, Queries, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared) == cudaSuccess &&
                         cudaFuncSetAttribute(PipelineDualEpi<4, 2, Queries, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared) == cudaSuccess;
                if (!dualOk) cudaGetLastError();
            }
        }
        if (!ok) cudaGetLastError();
        entry = devices.emplace(device, Support{ok, dualOk, prop.multiProcessorCount}).first;
    }
    if (!entry->second.ok) return false;
    // A descriptor is immutable in a graph. If its KV base is rebound at replay,
    // the loader uses cp.async with the live binding instead of the old TMA map.
    auto &cached = entry->second;
    const int rowBytes = rows[0].stride * (rows[0].key.fp8 ? 1 : 2);
    const bool scaled = rows[0].key.scaledIndexer;
    if (cached.base != rows[0].key.base || cached.rowBytes != rowBytes || cached.scaled != scaled) {
        CUtensorMap map{}, scaleMap{};
        if (!EncodeIndexerMaps(rows[0].key.base, rowBytes, scaled, map, scaleMap)) return false;
        cached.base = rows[0].key.base;
        cached.rowBytes = rowBytes;
        cached.scaled = scaled;
        cached.map = map;
        cached.scaleMap = scaleMap;
    }
    TmaBatch<Queries> batch{};
    batch.bindings.Bind(rows, count);
    batch.map = cached.map;
    batch.scaleMap = cached.scaleMap;
    batch.base = rows[0].key.base;
    batch.rowBytes = rowBytes;
    batch.scaled = scaled;
    const int owners = count / Queries;
    if constexpr (Queries > 1) {
        const bool useDual = cached.dualOk && !scaled;
        const bool emitTM = useDual && tileMax != nullptr && tileMaxStride >= ((capacity + 7) / 8);
        const int64_t capTiles = int64_t(owners) * ((int64_t(capacity) + 127) / 128);
        const int waveCap = (useDual && capacity >= 32768) ? 4 * cached.sms : 2 * cached.sms;
        const int desiredTasks = static_cast<int>(std::min<int64_t>(waveCap, std::max<int64_t>(owners, capTiles)));
        const int tasks = static_cast<int>(std::min(scratchBytes / sizeof(VerifyStripe), size_t(desiredTasks)));
        if (!input || (reinterpret_cast<uintptr_t>(input) & 7) || !scratch ||
            reinterpret_cast<uintptr_t>(scratch) % alignof(VerifyStripe) || tasks < owners) return false;
        for (int i = 0; i < count; ++i)
            if (reinterpret_cast<uintptr_t>(rows[i].query) & 15) return false;
        auto *schedule = static_cast<VerifyStripe *>(scratch);
        PrepareVerify<<<dim3(2, count + 1), 256, 0, stream>>>(batch, input, owners, tasks, schedule);
        if (cudaGetLastError() != cudaSuccess) return false;
        if (emitTM) {
            PipelineDualEpi<4, 2, Queries, true><<<tasks, 384, shared, stream>>>(weights, batch, schedule, tileMax, tileMaxStride);
            if (wroteTileMax) *wroteTileMax = true;
        } else if (useDual) {
            PipelineDualEpi<4, 2, Queries, false><<<tasks, 384, shared, stream>>>(weights, batch, schedule, nullptr, 0);
        } else {
            Pipeline<4, 2, Queries><<<tasks, 256, shared, stream>>>(weights, batch, schedule);
        }
    } else {
        const int maxStripes = std::min((capacity + 127) / 128, std::max(1, 2 * cached.sms / owners));
        int stripes = 1;
        while (2 * stripes <= maxStripes) stripes *= 2;
        Pipeline<4, 2, Queries><<<dim3(stripes, owners), 256, shared, stream>>>(weights, batch);
    }
    return cudaGetLastError() == cudaSuccess;
}

} // namespace naive_indexer_sm100

bool FastllmCudaNaiveIndexerSm100(const naive_indexer_sm100::Row *rows, int count, int capacity,
                                  const __nv_bfloat16 *weights, cudaStream_t stream) {
    return naive_indexer_sm100::Score<1>(rows, count, capacity, weights, stream);
}

bool FastllmCudaNaiveVerifyIndexerSm100(const naive_indexer_sm100::VerifyBatch &batch, int count, int capacity,
        const __nv_bfloat16 *query, const __nv_bfloat16 *weights, void *scratch, size_t scratchBytes,
        cudaStream_t stream, int groupQueries, unsigned *tileMax, int tileMaxStride, bool *wroteTileMax) {
    using namespace naive_indexer_sm100;
    if (groupQueries == WideVerifyQueries &&
        Score<WideVerifyQueries>(batch.rows, count, capacity, weights, stream, query, scratch, scratchBytes,
                                 tileMax, tileMaxStride, wroteTileMax)) return true;
    return Score<VerifyQueries>(batch.rows, count, capacity, weights, stream, query, scratch, scratchBytes,
                                tileMax, tileMaxStride, wroteTileMax);
}

bool FastllmCudaNaiveVerifyIndexerSm100(const naive_indexer_sm100::VerifyBatch &batch, int count, int capacity,
        const __nv_bfloat16 *query, const __nv_bfloat16 *weights, void *scratch, size_t scratchBytes,
        cudaStream_t stream) {
    return FastllmCudaNaiveVerifyIndexerSm100(batch, count, capacity, query, weights, scratch, scratchBytes,
                                              stream, naive_indexer_sm100::VerifyQueries);
}

bool FastllmCudaNaivePrefillIndexerSm100(const __nv_bfloat16 *query, const __nv_bfloat16 *weights,
        FastllmNaiveKV cache, int stride, int rows, int keys, int past, void *scratch, size_t scratchBytes,
        float *queryScales, float *scores, cudaStream_t stream) {
    using namespace naive_indexer_sm100;
    if (!query || !weights || !scratch || !queryScales || !scores || stride <= 0 ||
        rows < 128 || keys < 1024 || rows > 65535 * PrefillQueries || past < 0 ||
        int64_t(past) + rows > keys || !cache.base || cache.fp4 || (!cache.scaledIndexer && !cache.fp8) ||
        cache.offset || (cache.pages && cache.pageLen <= 0) ||
        ((uintptr_t(query) | uintptr_t(cache.base) | uintptr_t(scratch)) & 15)) return false;
    const size_t rowBytes = size_t(stride) * (cache.fp8 ? 1 : 2);
    if (rowBytes < (cache.scaledIndexer ? FastllmNaiveIndexerBytes : 128) || rowBytes % 16) return false;
    const size_t qBytes = size_t(rows) * 16 * 128;
    const bool gather = cache.pages || rowBytes != 128 || cache.scaledIndexer;
    if (scratchBytes < qBytes) return false;
    PagedPrefillKeys paged{};
    // A 128-row TMA must fit in one physical page, including the final partial tile.
    const bool readPages = cache.pages && cache.pageLen % PrefillKeys == 0 &&
        EncodeIndexerMaps(cache.base, rowBytes, cache.scaledIndexer, paged.map, paged.scaleMap);
    int blockKeys = keys;
    if (gather && !readPages) {
        const size_t packedRowBytes = 128 + (cache.scaledIndexer ? sizeof(float) : 0);
        blockKeys = std::min<size_t>(keys, (scratchBytes - qBytes) / packedRowBytes);
        if (blockKeys < keys) blockKeys -= blockKeys % PrefillKeys;
        if (!blockKeys) return false;
    }
    // An SM-specific fatbin may not contain the active Blackwell variant.
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, PrefillScores<PackedPrefillKeys>) != cudaSuccess || attr.binaryVersion < 100) {
        cudaGetLastError();
        return false;
    }
    auto *packedQ = static_cast<unsigned char *>(scratch);
    PackPrefillQueries<<<(rows * 16 + 7) / 8, 256, 0, stream>>>(query, reinterpret_cast<unsigned *>(packedQ), queryScales, rows * 16);
    if (readPages) {
        paged.key = cache;
        dim3 grid(1 + (keys - 1) / (PrefillKeys * PrefillTiles), (rows + PrefillQueries - 1) / PrefillQueries);
        const size_t shared = 16384 + (cache.scaledIndexer ? 2048 : 0);
        PrefillScores<<<grid, 128, shared, stream>>>(packedQ, queryScales, weights, paged, scores,
                                                    rows, keys, past, 0, keys);
        return cudaGetLastError() == cudaSuccess;
    }
    auto *packedK = packedQ + qBytes;
    auto *keyScales = cache.scaledIndexer ? reinterpret_cast<float *>(packedK + size_t(blockKeys) * 128) : nullptr;
    // The quantized Q is shared by all K blocks. Dense scores retain their
    // full logical stride so causal masking and ordered selection are unchanged.
    for (int first = 0; first < keys;) {
        int count = std::min(blockKeys, keys - first);
        if (gather) GatherPrefillIndexKeys<<<1 + (count - 1) / 16, 128, 0, stream>>>(
            cache, stride, first, count, reinterpret_cast<uint4 *>(packedK), keyScales);
        dim3 grid(1 + (count - 1) / (PrefillKeys * PrefillTiles), (rows + PrefillQueries - 1) / PrefillQueries);
        PrefillScores<<<grid, 128, 0, stream>>>(packedQ, queryScales, weights,
            PackedPrefillKeys{gather ? packedK : reinterpret_cast<const unsigned char *>(cache.base), keyScales}, scores,
            rows, keys, past, first, count);
        first += count;
    }
    return cudaGetLastError() == cudaSuccess;
}


namespace {

__device__ __forceinline__ uint64_t MakeSmemDesc(void *p) {
    cute::UMMA::SmemDescriptor d{};
    d.version_ = 1;
    d.layout_type_ = uint8_t(cute::UMMA::LayoutType::SWIZZLE_128B);
    d.start_address_ = naive_indexer_sm100::address(p) >> 4;
    d.stride_byte_offset_ = 1024 >> 4;
    return d;
}

__device__ __forceinline__ float DecodeOrderedScore(unsigned bits) {
    unsigned raw = (bits & 0x80000000u) ? (bits ^ 0x80000000u) : ~bits;
    return __uint_as_float(raw);
}

__device__ __forceinline__ uint64_t Relu2xF32x2(uint32_t lo_u, uint32_t hi_u) {
    float lo = __uint_as_float(lo_u), hi = __uint_as_float(hi_u);
    float alo, ahi;
    asm("abs.f32 %0, %1;" : "=f"(alo) : "f"(lo));
    asm("abs.f32 %0, %1;" : "=f"(ahi) : "f"(hi));
    uint64_t a, b, res;
    asm("mov.b64 %0, {%1, %2};" : "=l"(a) : "f"(lo), "f"(hi));
    asm("mov.b64 %0, {%1, %2};" : "=l"(b) : "f"(alo), "f"(ahi));
    asm("add.f32x2 %0, %1, %2;" : "=l"(res) : "l"(b), "l"(a));
    return res;
}

__device__ __forceinline__ void Dot16Pair2Acc(
        const uint32_t *va, const uint64_t *fA,
        const uint32_t *vb, const uint64_t *fB,
        float ks, float &outA, float &outB) {
    uint64_t a0, a1, b0, b1;
    uint64_t ra0 = Relu2xF32x2(va[0], va[1]), ra1 = Relu2xF32x2(va[2], va[3]);
    uint64_t rb0 = Relu2xF32x2(vb[0], vb[1]), rb1 = Relu2xF32x2(vb[2], vb[3]);
    asm("mul.f32x2 %0, %1, %2;" : "=l"(a0) : "l"(ra0), "l"(fA[0]));
    asm("mul.f32x2 %0, %1, %2;" : "=l"(a1) : "l"(ra1), "l"(fA[1]));
    asm("mul.f32x2 %0, %1, %2;" : "=l"(b0) : "l"(rb0), "l"(fB[0]));
    asm("mul.f32x2 %0, %1, %2;" : "=l"(b1) : "l"(rb1), "l"(fB[1]));
    #pragma unroll
    for (int k = 2; k < 8; k += 2) {
        uint64_t xa0 = Relu2xF32x2(va[2 * k],     va[2 * k + 1]);
        uint64_t xa1 = Relu2xF32x2(va[2 * k + 2], va[2 * k + 3]);
        uint64_t xb0 = Relu2xF32x2(vb[2 * k],     vb[2 * k + 1]);
        uint64_t xb1 = Relu2xF32x2(vb[2 * k + 2], vb[2 * k + 3]);
        asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(a0) : "l"(xa0), "l"(fA[k]),     "l"(a0));
        asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(a1) : "l"(xa1), "l"(fA[k + 1]), "l"(a1));
        asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(b0) : "l"(xb0), "l"(fB[k]),     "l"(b0));
        asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(b1) : "l"(xb1), "l"(fB[k + 1]), "l"(b1));
    }
    asm("add.f32x2 %0, %1, %2;" : "=l"(a0) : "l"(a0), "l"(a1));
    asm("add.f32x2 %0, %1, %2;" : "=l"(b0) : "l"(b0), "l"(b1));
    float alo, ahi, blo, bhi;
    asm("mov.b64 {%0, %1}, %2;" : "=f"(alo), "=f"(ahi) : "l"(a0));
    asm("mov.b64 {%0, %1}, %2;" : "=f"(blo), "=f"(bhi) : "l"(b0));
    outA = (alo + ahi) * ks;
    outB = (blo + bhi) * ks;
}

__device__ __forceinline__ void LoadTmem32(uint32_t addr, uint32_t *v) {
    cute::SM100::TMEM::LOAD::SM100_TMEM_LOAD_32dp32b32x::copy(addr,
        v[0],  v[1],  v[2],  v[3],  v[4],  v[5],  v[6],  v[7],
        v[8],  v[9],  v[10], v[11], v[12], v[13], v[14], v[15],
        v[16], v[17], v[18], v[19], v[20], v[21], v[22], v[23],
        v[24], v[25], v[26], v[27], v[28], v[29], v[30], v[31]);
}

__device__ __forceinline__ void TmaLoadPagedKeyTile(
        const naive_indexer_sm100::PagedPrefillKeys &p, int first,
        unsigned char *kDst, unsigned char *sDst, uint64_t *bar) {
    const int physical = p.key.PhysicalRow(first);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(naive_indexer_sm100::address(bar)),
                    "r"(p.key.scaledIndexer ? 18432 : 16384) : "memory");
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(naive_indexer_sm100::address(kDst)), "l"(&p.map), "r"(0), "r"(physical),
                    "r"(naive_indexer_sm100::address(bar)) : "memory");
    if (p.key.scaledIndexer) {
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                     :: "r"(naive_indexer_sm100::address(sDst)), "l"(&p.scaleMap), "r"(0), "r"(physical),
                        "r"(naive_indexer_sm100::address(bar)) : "memory");
    }
}

__global__ __launch_bounds__(128) void PrefillScoresSample16(
        const unsigned char *queries, const float *queryScales, const __nv_bfloat16 *weights,
        const unsigned char *sampleK, const float *sampleScales, float *samples, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    using namespace naive_indexer_sm100;
    const int t = threadIdx.x, firstQ = 16 * blockIdx.y;
    const int firstK = 1024 * blockIdx.x;
    extern __shared__ __align__(1024) unsigned char sampleSmem[];
    unsigned char *q = sampleSmem, *k = sampleSmem + 256 * 128;
    __shared__ __align__(16) float factors[256];
    __shared__ uint64_t barrier;
    __shared__ uint32_t tmem;
    if (t < 32) {
        cute::TMEM::Allocator1Sm a;
        a.allocate(256, &tmem);
        a.release_allocation_lock();
    }
    if (!t) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(address(&barrier)));
    for (int j = t; j < 256; j += 128) {
        const int r = firstQ + (j >> 4);
        const size_t head = size_t(r) * 16 + (j & 15);
        factors[j] = r < rows ? 0.5f * float(weights[head]) * queryScales[head] : 0.f;
    }
    for (int j = t; j < 256 * 8; j += 128) {
        const int h = j >> 3, off = (j & 7) << 4, r = firstQ + (h >> 4);
        LoadVector(q + h * 128 + (off ^ ((h & 7) << 4)),
                   queries + (size_t(min(rows - 1, r)) * 16 + (h & 15)) * 128 + off, r < rows);
    }
    asm volatile("cp.async.commit_group; cp.async.wait_all; fence.mbarrier_init.release.cluster; fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    const uint64_t instr = cute::UMMA::make_runtime_instr_desc<cutlass::float_e4m3_t,
        cutlass::float_e4m3_t, float, 128, 256, cute::UMMA::Major::K, cute::UMMA::Major::K>();
    const uint64_t qd = MakeSmemDesc(q), kd = MakeSmemDesc(k);
    const uint32_t dpOff = uint32_t(t >> 5) << 21;
    for (int sub = 0; sub < 8; ++sub) {
        for (int j = t; j < 128 * 8; j += 128) {
            const int r = j >> 3, off = (j & 7) << 4;
            LoadVector(k + r * 128 + (off ^ ((r & 7) << 4)),
                       sampleK + (firstK + sub * 128 + r) * 128 + off, true);
        }
        asm volatile("cp.async.commit_group; cp.async.wait_all; fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (t < 32) {
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            #pragma unroll
            for (int d = 0; d < 128; d += 32)
                cute::SM100_MMA_F8F6F4_SS::fma(kd + d / 16, qd + d / 16, tmem, d != 0, instr);
            if (!t)
                asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                             :: "r"(address(&barrier)) : "memory");
        }
        wait_bar(&barrier, sub & 1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const int col = firstK + sub * 128 + t;
        const float ks = sampleScales ? sampleScales[col] : 1.f;
        for (int i = 0; i < 16; i += 2) {
            uint32_t v[32];
            LoadTmem32(tmem + dpOff + i * 16, v);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            float v0, v1;
            Dot16Pair2Acc(v, reinterpret_cast<const uint64_t *>(factors + i * 16),
                          v + 16, reinterpret_cast<const uint64_t *>(factors + (i + 1) * 16), ks, v0, v1);
            if (firstQ + i < rows) samples[size_t(firstQ + i) * SampleKeys + col] = v0;
            if (firstQ + i + 1 < rows) samples[size_t(firstQ + i + 1) * SampleKeys + col] = v1;
        }
        __syncthreads();
    }
    if (t < 32) {
        cute::TMEM::Allocator1Sm a;
        a.free(tmem, 256);
    }
#endif
}

__global__ void SampleCutoffHist(const float *samples, unsigned *cut, int past, int length) {
    using namespace naive_indexer_sm100;
    constexpr int threads = 256, items = SampleKeys / threads;
    using Scan = cub::BlockScan<int, threads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ unsigned hist[256], prefix;
    __shared__ int rank;
    const int row = blockIdx.x, t = threadIdx.x, lane = t & 31;
    const int valid = int((int64_t(past + row + 1) * SampleKeys + length - 1) / length);
    const int target = min(valid - 1, max(0, int(int64_t(3800) * SampleKeys / length) - 1));
    unsigned keys[items];
    const float *src = samples + size_t(row) * SampleKeys;
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const int j = t + i * threads;
        keys[i] = j < valid ? naive_topk::OrderedScoreBits(src[j]) : 0u;
    }
    if (!t) { prefix = 0; rank = target + 1; }
    __syncthreads();
    unsigned mask = 0;
    #pragma unroll
    for (int shift = 24; shift >= 16; shift -= 8) {
        const unsigned prev = prefix;
        const int wanted = rank;
        hist[t] = 0;
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < items; ++i) {
            const int bucket = ((keys[i] & mask) == prev) ? int((keys[i] >> shift) & 255u) : 256;
            const unsigned peers = __match_any_sync(0xffffffff, bucket);
            if (bucket < 256 && lane == __ffs(peers) - 1) atomicAdd(&hist[bucket], __popc(peers));
        }
        __syncthreads();
        const int bin = 255 - t;
        const int n = int(hist[bin]);
        int before;
        Scan(scan).ExclusiveSum(n, before);
        if (before < wanted && before + n >= wanted) {
            prefix = prev | (unsigned(bin) << shift);
            rank = wanted - before;
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    if (!t) cut[row] = prefix;
}

// 4-Warpgroup (640-thread) zero-dense-write SM100/103 Indexer prefill scorer.
// - 16 queries/CTA (4 queries/WG -> 4 active epilogue warps/SMSP, 0 reg spills)
// - 6-stage paged TMA K/scale pipeline + double-buffered 128x256 FP8 UMMA
// - Zero bar.sync inside K-tile loop; warp-private 64-entry SMEM ring buffers
//   flushed as 256B coalesced streaming stores (st.global.cs.u64)
template <int Stages>
__global__ __launch_bounds__(640) void PrefillScoresSet4WG(
        const unsigned char *queries, const float *queryScales, const __nv_bfloat16 *weights,
        const __grid_constant__ naive_indexer_sm100::PagedPrefillKeys paged, const unsigned *cut,
        unsigned long long *pairs, int *counts,
        int rows, int past, int length) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    using namespace naive_indexer_sm100;
    constexpr int QPerCTA = 16;
    constexpr int Outputs = 2;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int qGroup = (gridDim.y - 1) - int(blockIdx.y);
    const int qBase = qGroup * QPerCTA;
    constexpr int keyBegin = 0;
    const int keyEnd = length;
    const int maxKey = min(keyEnd, past + min(rows, qBase + QPerCTA));
    const int liveTiles = (max(0, maxKey - keyBegin) + 127) / 128;

    if (liveTiles <= 0) {
        if (t < QPerCTA && qBase + t < rows) counts[qBase + t] = 0;
        return;
    }

    extern __shared__ __align__(1024) unsigned char smem[];
    unsigned char *qSmem = smem;
    unsigned char *kSmem = qSmem + 32768;
    unsigned char *sSmem = kSmem + Stages * 16384;
    uint64_t *ringBase = reinterpret_cast<uint64_t *>(sSmem + Stages * 2048);

    __shared__ __align__(16) float factors[4][4][16];
    __shared__ float qCutF[4][4];
    __shared__ int smemWp[16];
    __shared__ uint64_t fullK[Stages], emptyK[Stages], fullC[Outputs], emptyC[Outputs];
    __shared__ uint32_t tmem;

    if (warp == 0) {
        cute::TMEM::Allocator1Sm a;
        a.allocate(Outputs * 256, &tmem);
        a.release_allocation_lock();
    }
    if (t == 0) {
        for (int s = 0; s < Stages; ++s) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(address(&fullK[s])));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 16;" :: "r"(address(&emptyK[s])));
        }
        for (int o = 0; o < Outputs; ++o) {
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(address(&fullC[o])));
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 16;" :: "r"(address(&emptyC[o])));
        }
    }
    for (int j = t; j < 256 * 8; j += 640) {
        const int h = j >> 3, off = (j & 7) << 4, r = qBase + (h >> 4);
        LoadVector(qSmem + h * 128 + (off ^ ((h & 7) << 4)),
                   queries + (size_t(min(rows - 1, r)) * 16 + (h & 15)) * 128 + off, r < rows);
    }
    if (t < 256) {
        const int r = qBase + (t >> 4), head = t & 15;
        const int wg = (t >> 6) & 3, qi = (t >> 4) & 3;
        factors[wg][qi][head] = r < rows ? 0.5f * float(weights[size_t(r) * 16 + head]) * queryScales[size_t(r) * 16 + head] : 0.f;
    }
    if (t < QPerCTA) {
        const int wg = t >> 2, qi = t & 3, r = qBase + t;
        qCutF[wg][qi] = r < rows ? DecodeOrderedScore(cut[r]) : INFINITY;
        smemWp[t] = 0;
    }
    asm volatile("cp.async.commit_group; cp.async.wait_all; fence.mbarrier_init.release.cluster; fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (t < 16) {
        #pragma unroll
        for (int s = 0; s < Stages; ++s) arrive_bar(&emptyK[s]);
        #pragma unroll
        for (int o = 0; o < Outputs; ++o) arrive_bar(&emptyC[o]);
    }
    __syncthreads();

    if (warp >= 16) {
        if (warp == 16) {
            if (lane == 0) {
                for (int tile = 0; tile < liveTiles; ++tile) {
                    const int s = tile % Stages, kPhase = (tile / Stages) & 1;
                    wait_bar(&emptyK[s], kPhase);
                    TmaLoadPagedKeyTile(paged, keyBegin + tile * 128,
                                        kSmem + s * 16384, sSmem + s * 2048, &fullK[s]);
                }
            }
        } else if (warp == 17) {
            const uint64_t instr = cute::UMMA::make_runtime_instr_desc<cutlass::float_e4m3_t,
                cutlass::float_e4m3_t, float, 128, 256, cute::UMMA::Major::K, cute::UMMA::Major::K>();
            const uint64_t qd = MakeSmemDesc(qSmem);
            for (int tile = 0; tile < liveTiles; ++tile) {
                const int s = tile % Stages, kPhase = (tile / Stages) & 1;
                const int out = tile & 1, cPhase = (tile >> 1) & 1;
                if (lane == 0) {
                    wait_bar(&fullK[s], kPhase);
                    wait_bar(&emptyC[out], cPhase);
                }
                __syncwarp();
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                const uint64_t kd = MakeSmemDesc(kSmem + s * 16384);
                const uint32_t tmemAddr = tmem + out * 256;
                #pragma unroll
                for (int d = 0; d < 128; d += 32)
                    cute::SM100_MMA_F8F6F4_SS::fma(kd + d / 16, qd + d / 16, tmemAddr, d != 0, instr);
                if (lane == 0) {
                    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                                 :: "r"(address(&fullC[out])) : "memory");
                }
            }
        }
    } else {
        const int wg = t >> 7, row = t & 127, warpInWg = row >> 5;
        const uint32_t dpOff = uint32_t(warpInWg) << 21;
        const unsigned earlierMask = (1u << lane) - 1u;
        const int qWgBase = qBase + wg * 4, qWgLocal = wg * 4;
        uint64_t *wBuf = ringBase + (warp * 4) * 64;
        const float c0 = qCutF[wg][0], c1 = qCutF[wg][1], c2 = qCutF[wg][2], c3 = qCutF[wg][3];
        uint32_t ringState = 0;

        auto push_and_maybe_flush = [&](int qi, float val, float cutF, int col, auto checkCausalTag) {
            constexpr bool CheckCausal = decltype(checkCausalTag)::value;
            bool hit = (val >= cutF);
            if constexpr (CheckCausal) hit = hit && (col < keyEnd) && (col <= past + qWgBase + qi);
            const unsigned m = __ballot_sync(0xffffffff, hit);
            if (m) {
                int rByte = int((ringState >> (qi * 8)) & 0xffu);
                int rHead = (rByte >> 7) << 5, rCnt = rByte & 0x3f;
                const int nHit = __popc(m);
                if (hit) {
                    const int slot = (rHead + rCnt + __popc(m & earlierMask)) & 63;
                    wBuf[qi * 64 + slot] = naive_topk::TopKOrder(naive_topk::OrderedScoreBits(val), col);
                }
                rCnt += nHit;
                if (rCnt >= 32) {
                    const int qIdx = qWgBase + qi;
                    int base = 0;
                    if (lane == 0) {
                        base = atomicAdd(&smemWp[qWgLocal + qi], 32);
                    }
                    base = __shfl_sync(0xffffffff, base, 0);
                    __syncwarp();
                    const int dstSlot = base + lane;
                    if (dstSlot < PrefillSetCapacity) {
                        const uint64_t v = wBuf[qi * 64 + rHead + lane];
                        uint64_t *dstPtr = reinterpret_cast<uint64_t *>(&pairs[size_t(qIdx) * PrefillSetCapacity + dstSlot]);
                        asm volatile("st.global.cs.u64 [%0], %1;" :: "l"(dstPtr), "l"(v) : "memory");
                    }
                    rHead ^= 32;
                    rCnt -= 32;
                }
                ringState = (ringState & ~(0xffu << (qi * 8))) | (uint32_t(((rHead >> 5) << 7) | rCnt) << (qi * 8));
            }
        };

        const int minValidEnd = min(keyEnd, past + qWgBase + 1);
        const int fullTiles = min(liveTiles, max(0, (minValidEnd - keyBegin) / 128));

        auto run_tile = [&](int tile, auto checkCausalTag) {
            const int s = tile % Stages, out = tile & 1, cPhase = (tile >> 1) & 1;
            const int col = keyBegin + tile * 128 + row;
            if (lane == 0) wait_bar(&fullC[out], cPhase);
            __syncwarp();
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            const float ks = paged.key.scaledIndexer ? reinterpret_cast<const float *>(sSmem + s * 2048)[4 * row] : 1.f;
            const uint32_t baseTmem = tmem + out * 256 + wg * 64 + dpOff;
            uint32_t va[32], vb[32];
            LoadTmem32(baseTmem + 0, va);
            LoadTmem32(baseTmem + 32, vb);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            if (lane == 0) {
                arrive_bar(&emptyC[out]);
                arrive_bar(&emptyK[s]);
            }
            float v0, v1, v2, v3;
            Dot16Pair2Acc(va,      reinterpret_cast<const uint64_t *>(factors[wg][0]),
                          va + 16, reinterpret_cast<const uint64_t *>(factors[wg][1]), ks, v0, v1);
            push_and_maybe_flush(0, v0, c0, col, checkCausalTag);
            push_and_maybe_flush(1, v1, c1, col, checkCausalTag);
            Dot16Pair2Acc(vb,      reinterpret_cast<const uint64_t *>(factors[wg][2]),
                          vb + 16, reinterpret_cast<const uint64_t *>(factors[wg][3]), ks, v2, v3);
            push_and_maybe_flush(2, v2, c2, col, checkCausalTag);
            push_and_maybe_flush(3, v3, c3, col, checkCausalTag);
        };

        for (int tile = 0; tile < fullTiles; ++tile) run_tile(tile, std::false_type{});
        for (int tile = fullTiles; tile < liveTiles; ++tile) run_tile(tile, std::true_type{});

        for (int qi = 0; qi < 4; ++qi) {
            const int rByte = int((ringState >> (qi * 8)) & 0xffu);
            const int rHead = (rByte >> 7) << 5, rCnt = rByte & 0x3f;
            if (rCnt > 0) {
                const int qIdx = qWgBase + qi;
                int base = 0;
                if (lane == 0) {
                    base = atomicAdd(&smemWp[qWgLocal + qi], rCnt);
                }
                base = __shfl_sync(0xffffffff, base, 0);
                __syncwarp();
                if (lane < rCnt && base + lane < PrefillSetCapacity) {
                    const uint64_t v = wBuf[qi * 64 + ((rHead + lane) & 63)];
                    uint64_t *dstPtr = reinterpret_cast<uint64_t *>(&pairs[size_t(qIdx) * PrefillSetCapacity + base + lane]);
                    asm volatile("st.global.cs.u64 [%0], %1;" :: "l"(dstPtr), "l"(v) : "memory");
                }
            }
        }
    }
    __syncthreads();
    if (t < QPerCTA && qBase + t < rows) counts[qBase + t] = smemWp[t];
    if (warp == 0) {
        cute::TMEM::Allocator1Sm a;
        a.free(tmem, Outputs * 256);
    }
#endif
}

// Persistent 148-CTA dynamic work-queue variant of PrefillScoresSet4WG.
// Eliminates wave-tail quantization for non-wave-aligned request sizes by splitting
// each 16-query group across `splits` K-chunks and dynamically load-balancing in
// reverse causal order (longest K prefixes first).
template <int Stages>
__global__ __launch_bounds__(640) void PrefillScoresSet4WGPersistent(
        const unsigned char *queries, const float *queryScales, const __nv_bfloat16 *weights,
        const __grid_constant__ naive_indexer_sm100::PagedPrefillKeys paged, const unsigned *cut,
        unsigned long long *pairs, int *counts, int *workCounter,
        int rows, int past, int length, int splits, int tilesPerSplit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    using namespace naive_indexer_sm100;
    constexpr int QPerCTA = 16;
    constexpr int Outputs = 2;

    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int qGroups = (rows + QPerCTA - 1) / QPerCTA;
    const int totalWork = qGroups * splits;

    extern __shared__ __align__(1024) unsigned char smem[];
    unsigned char *qSmem = smem;
    unsigned char *kSmem = qSmem + 32768;
    unsigned char *sSmem = kSmem + Stages * 16384;
    uint64_t *ringBase = reinterpret_cast<uint64_t *>(sSmem + Stages * 2048);

    __shared__ __align__(16) float factors[4][4][16];
    __shared__ float qCutF[4][4];
    __shared__ uint64_t fullK[Stages], emptyK[Stages], fullC[Outputs], emptyC[Outputs];
    __shared__ uint32_t tmem;
    __shared__ int smemWid;

    if (warp == 0) {
        cute::TMEM::Allocator1Sm a;
        a.allocate(Outputs * 256, &tmem);
        a.release_allocation_lock();
    }
    __syncthreads();

    while (true) {
        if (t == 0) smemWid = atomicAdd(workCounter, 1);
        __syncthreads();
        const int wid = smemWid;
        if (wid >= totalWork) break;

        const int qGroup = (qGroups - 1) - (wid / splits);
        const int split = wid % splits;
        const int qBase = qGroup * QPerCTA;
        const int keyBegin = split * tilesPerSplit * 128;
        const int keyEnd = min(length, keyBegin + tilesPerSplit * 128);
        const int maxKey = min(keyEnd, past + min(rows, qBase + QPerCTA));
        const int liveTiles = (max(0, maxKey - keyBegin) + 127) / 128;
        if (liveTiles <= 0) {
            __syncthreads();
            continue;
        }

        if (t == 0) {
            for (int s = 0; s < Stages; ++s) {
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(address(&fullK[s])));
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 16;" :: "r"(address(&emptyK[s])));
            }
            for (int o = 0; o < Outputs; ++o) {
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(address(&fullC[o])));
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 16;" :: "r"(address(&emptyC[o])));
            }
        }
        for (int j = t; j < 256 * 8; j += 640) {
            const int h = j >> 3, off = (j & 7) << 4, r = qBase + (h >> 4);
            LoadVector(qSmem + h * 128 + (off ^ ((h & 7) << 4)),
                       queries + (size_t(min(rows - 1, r)) * 16 + (h & 15)) * 128 + off, r < rows);
        }
        if (t < 256) {
            const int r = qBase + (t >> 4), head = t & 15;
            const int wg = (t >> 6) & 3, qi = (t >> 4) & 3;
            factors[wg][qi][head] = r < rows ? 0.5f * float(weights[size_t(r) * 16 + head]) * queryScales[size_t(r) * 16 + head] : 0.f;
        }
        if (t < QPerCTA) {
            const int wg = t >> 2, qi = t & 3, r = qBase + t;
            qCutF[wg][qi] = r < rows ? DecodeOrderedScore(cut[r]) : INFINITY;
        }
        asm volatile("cp.async.commit_group; cp.async.wait_all; fence.mbarrier_init.release.cluster; fence.proxy.async.shared::cta;" ::: "memory");
        __syncthreads();
        if (t < 16) {
            #pragma unroll
            for (int s = 0; s < Stages; ++s) arrive_bar(&emptyK[s]);
            #pragma unroll
            for (int o = 0; o < Outputs; ++o) arrive_bar(&emptyC[o]);
        }
        __syncthreads();

        if (warp >= 16) {
            if (warp == 16) {
                if (lane == 0) {
                    for (int tile = 0; tile < liveTiles; ++tile) {
                        const int s = tile % Stages, kPhase = (tile / Stages) & 1;
                        wait_bar(&emptyK[s], kPhase);
                        TmaLoadPagedKeyTile(paged, keyBegin + tile * 128,
                                            kSmem + s * 16384, sSmem + s * 2048, &fullK[s]);
                    }
                }
            } else if (warp == 17) {
                const uint64_t instr = cute::UMMA::make_runtime_instr_desc<cutlass::float_e4m3_t,
                    cutlass::float_e4m3_t, float, 128, 256, cute::UMMA::Major::K, cute::UMMA::Major::K>();
                const uint64_t qd = MakeSmemDesc(qSmem);
                for (int tile = 0; tile < liveTiles; ++tile) {
                    const int s = tile % Stages, kPhase = (tile / Stages) & 1;
                    const int out = tile & 1, cPhase = (tile >> 1) & 1;
                    if (lane == 0) {
                        wait_bar(&fullK[s], kPhase);
                        wait_bar(&emptyC[out], cPhase);
                    }
                    __syncwarp();
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                    const uint64_t kd = MakeSmemDesc(kSmem + s * 16384);
                    const uint32_t tmemAddr = tmem + out * 256;
                    #pragma unroll
                    for (int d = 0; d < 128; d += 32)
                        cute::SM100_MMA_F8F6F4_SS::fma(kd + d / 16, qd + d / 16, tmemAddr, d != 0, instr);
                    if (lane == 0) {
                        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                                     :: "r"(address(&fullC[out])) : "memory");
                    }
                }
            }
        } else {
            const int wg = t >> 7, row = t & 127, warpInWg = row >> 5;
            const uint32_t dpOff = uint32_t(warpInWg) << 21;
            const unsigned earlierMask = (1u << lane) - 1u;
            const int qWgBase = qBase + wg * 4;
            uint64_t *wBuf = ringBase + (warp * 4) * 64;
            const float c0 = qCutF[wg][0], c1 = qCutF[wg][1], c2 = qCutF[wg][2], c3 = qCutF[wg][3];
            uint32_t ringState = 0;

            auto push_and_maybe_flush = [&](int qi, float val, float cutF, int col, auto checkCausalTag) {
                constexpr bool CheckCausal = decltype(checkCausalTag)::value;
                bool hit = (val >= cutF);
                if constexpr (CheckCausal) hit = hit && (col < keyEnd) && (col <= past + qWgBase + qi);
                const unsigned m = __ballot_sync(0xffffffff, hit);
                if (m) {
                    int rByte = int((ringState >> (qi * 8)) & 0xffu);
                    int rHead = (rByte >> 7) << 5, rCnt = rByte & 0x3f;
                    const int nHit = __popc(m);
                    if (hit) {
                        const int slot = (rHead + rCnt + __popc(m & earlierMask)) & 63;
                        wBuf[qi * 64 + slot] = naive_topk::TopKOrder(naive_topk::OrderedScoreBits(val), col);
                    }
                    rCnt += nHit;
                    if (rCnt >= 32) {
                        const int qIdx = qWgBase + qi;
                        int base = 0;
                        if (lane == 0) base = atomicAdd(&counts[qIdx], 32);
                        base = __shfl_sync(0xffffffff, base, 0);
                        __syncwarp();
                        const int dstSlot = base + lane;
                        if (dstSlot < PrefillSetCapacity) {
                            const uint64_t v = wBuf[qi * 64 + rHead + lane];
                            uint64_t *dstPtr = reinterpret_cast<uint64_t *>(&pairs[size_t(qIdx) * PrefillSetCapacity + dstSlot]);
                            asm volatile("st.global.cs.u64 [%0], %1;" :: "l"(dstPtr), "l"(v) : "memory");
                        }
                        rHead ^= 32;
                        rCnt -= 32;
                    }
                    ringState = (ringState & ~(0xffu << (qi * 8))) | (uint32_t(((rHead >> 5) << 7) | rCnt) << (qi * 8));
                }
            };

            const int minValidEnd = min(keyEnd, past + qWgBase + 1);
            const int fullTiles = min(liveTiles, max(0, (minValidEnd - keyBegin) / 128));

            auto run_tile = [&](int tile, auto checkCausalTag) {
                const int s = tile % Stages, out = tile & 1, cPhase = (tile >> 1) & 1;
                const int col = keyBegin + tile * 128 + row;
                if (lane == 0) wait_bar(&fullC[out], cPhase);
                __syncwarp();
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                const float ks = paged.key.scaledIndexer ? reinterpret_cast<const float *>(sSmem + s * 2048)[4 * row] : 1.f;
                const uint32_t baseTmem = tmem + out * 256 + wg * 64 + dpOff;
                uint32_t va[32], vb[32];
                LoadTmem32(baseTmem + 0, va);
                LoadTmem32(baseTmem + 32, vb);
                asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
                if (lane == 0) {
                    arrive_bar(&emptyC[out]);
                    arrive_bar(&emptyK[s]);
                }
                float v0, v1, v2, v3;
                Dot16Pair2Acc(va,      reinterpret_cast<const uint64_t *>(factors[wg][0]),
                              va + 16, reinterpret_cast<const uint64_t *>(factors[wg][1]), ks, v0, v1);
                push_and_maybe_flush(0, v0, c0, col, checkCausalTag);
                push_and_maybe_flush(1, v1, c1, col, checkCausalTag);
                Dot16Pair2Acc(vb,      reinterpret_cast<const uint64_t *>(factors[wg][2]),
                              vb + 16, reinterpret_cast<const uint64_t *>(factors[wg][3]), ks, v2, v3);
                push_and_maybe_flush(2, v2, c2, col, checkCausalTag);
                push_and_maybe_flush(3, v3, c3, col, checkCausalTag);
            };

            for (int tile = 0; tile < fullTiles; ++tile) run_tile(tile, std::false_type{});
            for (int tile = fullTiles; tile < liveTiles; ++tile) run_tile(tile, std::true_type{});

            for (int qi = 0; qi < 4; ++qi) {
                const int rByte = int((ringState >> (qi * 8)) & 0xffu);
                const int rHead = (rByte >> 7) << 5, rCnt = rByte & 0x3f;
                if (rCnt > 0) {
                    const int qIdx = qWgBase + qi;
                    int base = 0;
                    if (lane == 0) base = atomicAdd(&counts[qIdx], rCnt);
                    base = __shfl_sync(0xffffffff, base, 0);
                    __syncwarp();
                    if (lane < rCnt && base + lane < PrefillSetCapacity) {
                        const uint64_t v = wBuf[qi * 64 + ((rHead + lane) & 63)];
                        uint64_t *dstPtr = reinterpret_cast<uint64_t *>(&pairs[size_t(qIdx) * PrefillSetCapacity + base + lane]);
                        asm volatile("st.global.cs.u64 [%0], %1;" :: "l"(dstPtr), "l"(v) : "memory");
                    }
                }
            }
        }
        __syncthreads();
    }

    if (warp == 0) {
        cute::TMEM::Allocator1Sm a;
        a.free(tmem, Outputs * 256);
    }
#endif
}

} // namespace

bool FastllmCudaNaivePrefillSetSm100(const __nv_bfloat16 *query, const __nv_bfloat16 *weights,
        FastllmNaiveKV cache, int stride, int rows, int keys, int past, void *scratch, size_t scratchBytes,
        float *queryScales, float *workspace, size_t workspaceBytes, int *indices, cudaStream_t stream,
        bool sortOutput) {
    using namespace naive_indexer_sm100;
    if (rows < 1 || rows > 65535 || past < 16384 || int64_t(past) + rows > keys ||
            !cache.pages || cache.pageLen <= 0 || cache.pageLen % PrefillKeys || cache.fp4 || cache.offset ||
            (!cache.fp8 && !cache.scaledIndexer) || !query || !weights || !workspace || !indices ||
            !queryScales || !scratch || !cache.base || stride <= 0 ||
            ((uintptr_t(query) | uintptr_t(cache.base) | uintptr_t(scratch) | uintptr_t(workspace)) & 15))
        return false;
    size_t rowBytes = size_t(stride) * (cache.fp8 ? 1 : 2);
    PagedPrefillKeys paged{};
    if (rowBytes < (cache.scaledIndexer ? FastllmNaiveIndexerBytes : 128) || rowBytes % 16 ||
            !EncodeIndexerMaps(cache.base, rowBytes, cache.scaledIndexer, paged.map, paged.scaleMap)) return false;

    const int length = past + rows;
    const size_t qBytes = size_t(rows) * 16 * 128;
    const size_t scratchNeeded = qBytes + size_t(rows) * (sizeof(unsigned) + 2 * sizeof(int)) + 32;
    const size_t sampleBytes = size_t(SampleKeys) * (128 + sizeof(float) + size_t(rows) * sizeof(float));
    const size_t pairsBytes = size_t(rows) * PrefillSetCapacity * sizeof(unsigned long long);
    const size_t needed = std::max(sampleBytes, pairsBytes);
    if (scratchBytes < scratchNeeded || workspaceBytes < needed) return false;

    constexpr int Stages = 6;
    constexpr size_t scoreSmem = 32768 + Stages * 18432 + 32768; // 176 KB
    constexpr size_t sampleSmem = 49152;
    static std::atomic<uint64_t> smemReadyMask{0};
    int dev = 0;
    cudaGetDevice(&dev);
    const uint64_t devBit = (dev >= 0 && dev < 64) ? (1ull << dev) : 0ull;
    if (!devBit || !(smemReadyMask.load(std::memory_order_acquire) & devBit)) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, PrefillScoresSet4WG<Stages>) != cudaSuccess ||
                attr.binaryVersion < 100) {
            cudaGetLastError();
            return false;
        }
        if (cudaFuncSetAttribute(PrefillScoresSample16, cudaFuncAttributeMaxDynamicSharedMemorySize, sampleSmem) != cudaSuccess ||
                cudaFuncSetAttribute(PrefillScoresSet4WG<Stages>, cudaFuncAttributeMaxDynamicSharedMemorySize, scoreSmem) != cudaSuccess ||
                cudaFuncSetAttribute(PrefillScoresSet4WGPersistent<Stages>, cudaFuncAttributeMaxDynamicSharedMemorySize, scoreSmem) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        if (devBit) smemReadyMask.fetch_or(devBit, std::memory_order_release);
    }

    auto *q = static_cast<unsigned char *>(scratch);
    auto *cut = reinterpret_cast<unsigned *>(q + qBytes);
    auto *retryCount = reinterpret_cast<int *>(cut + rows);
    auto *workCounter = retryCount + 1;
    auto *counts = workCounter + 1;
    auto *retryRows = counts + rows;
    auto *sampleK = reinterpret_cast<unsigned char *>(workspace);
    auto *scales = reinterpret_cast<float *>(sampleK + SampleKeys * 128);
    auto *samples = scales + SampleKeys;
    auto *pairs = reinterpret_cast<unsigned long long *>(workspace);
    paged.key = cache;

    PackPrefillQueries<<<(rows * 16 + 7) / 8, 256, 0, stream>>>(query, reinterpret_cast<unsigned *>(q), queryScales, rows * 16);
    GatherSampleKeys<<<SampleKeys / 16, 128, 0, stream>>>(cache, stride, length, reinterpret_cast<uint4 *>(sampleK), scales);
    const int qGroups = (rows + 15) / 16;
    PrefillScoresSample16<<<dim3(2, qGroups), 128, sampleSmem, stream>>>(
        q, queryScales, weights, sampleK, cache.scaledIndexer ? scales : nullptr, samples, rows);
    SampleCutoffHist<<<rows, 256, 0, stream>>>(samples, cut, past, length);

    const int totalTiles = (length + 127) / 128;
    // Use persistent 148-CTA dynamic SplitK whenever qGroups is not already >=95% wave-aligned.
    const int rem = qGroups % 148;
    const bool wellAligned = qGroups >= 148 && (rem == 0 || rem >= 136);
    int splits = 1;
    if (!wellAligned && totalTiles >= 16) {
        const int targetWork = 4 * 148;
        splits = std::min(32, std::min(totalTiles / 4, (targetWork + qGroups - 1) / qGroups));
        splits = std::max(2, splits);
    }
    if (splits > 1) {
        // Zero retryCount, workCounter, and counts[0..rows-1] in one contiguous memset!
        cudaMemsetAsync(retryCount, 0, (size_t(rows) + 2) * sizeof(int), stream);
        const int tilesPerSplit = (totalTiles + splits - 1) / splits;
        const int grid = std::min(148, qGroups * splits);
        PrefillScoresSet4WGPersistent<Stages><<<grid, 640, scoreSmem, stream>>>(
            q, queryScales, weights, paged, cut, pairs, counts, workCounter,
            rows, past, length, splits, tilesPerSplit);
    } else {
        cudaMemsetAsync(retryCount, 0, sizeof(int), stream);
        PrefillScoresSet4WG<Stages><<<dim3(1, qGroups), 640, scoreSmem, stream>>>(
            q, queryScales, weights, paged, cut, pairs, counts, rows, past, length);
    }
    if (sortOutput)
        SelectPrefillSetUnordered<true><<<rows, 512, 0, stream>>>(pairs, counts, indices, retryRows, retryCount);
    else
        SelectPrefillSetUnordered<false><<<rows, 512, 0, stream>>>(pairs, counts, indices, retryRows, retryCount);
    RetryPrefillRowsSm100<<<std::min(rows, 148), 512, 0, stream>>>(
        q, queryScales, weights, cache, stride, length, past, retryRows, retryCount, indices);
    return cudaGetLastError() == cudaSuccess;
}
