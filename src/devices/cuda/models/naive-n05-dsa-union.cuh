// Included by the Blackwell prefill translation unit after the FMHA types.
namespace blackwell_dsa {
constexpr int UnionKeys = 2048, UnionCapacity = UnionRows * UnionKeys;
constexpr int UnionWords = UnionCapacity / 32;

// Compact positions and logical masks share the same workspace.
// Longer staged histories borrow one extra logical bitmap per query row.
constexpr int MaxBitmapWords = 8192;
constexpr int ValueLoadWarp = 15;
struct UnionKV {
    const int *positions, *lengths;
    const uint32_t *bits;
    FastllmNaiveKV key, value;
    const BF16 *stagedKey, *stagedValue;
    int keyStride, kvHeads, stagedHeads, positionStride, maskStride;
    bool staged;
};

// One CTA owns a group. Load and validate each TopK ID exactly once, then reuse
// the registers to construct both the sorted union and its per-query memberships.
__global__ __launch_bounds__(512) void BuildUnion(const int *indices, int *positions, int *lengths,
        uint32_t *bits, TileSpan *spans, int rows, int past, int keep, int windowWords, bool adaptive,
        int positionStride, int maskStride) {
    constexpr int threads = 512, perThread = UnionCapacity / threads;
    using Scan = cub::BlockScan<int, threads>;
    __shared__ typename Scan::TempStorage scan;
    __shared__ int low, high;
    extern __shared__ uint32_t memory[];
    uint32_t *present = memory;
    int *offset = reinterpret_cast<int *>(present + windowWords);
    uint32_t *members = present + 2 * windowWords;
    const int t = threadIdx.x, group = blockIdx.x, first = group * UnionRows;
    const int n = min(UnionRows, rows - first);
    if (!t) { low = INT_MAX; high = -1; }
    __syncthreads();
    int held[perThread], lo = INT_MAX, hi = -1;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < perThread; ++i) {
        int entry = i * threads + t, row = entry / UnionKeys;
        const int col = entry % UnionKeys;
        int k = row < n && col < keep ? indices[size_t(first + row) * keep + col] : -1;
        k = k <= past + first + row ? k : -1;
        held[i] = k;
        if (k >= 0) { lo = min(lo,k); hi = max(hi,k); }
    }
    for (int step = 16; step; step /= 2) {
        lo = min(lo,__shfl_down_sync(0xffffffff,lo,step));
        hi = max(hi,__shfl_down_sync(0xffffffff,hi,step));
    }
    if (!(t % 32)) { atomicMin(&low,lo); atomicMax(&high,hi); }
    __syncthreads();
    const int firstKey = high < 0 ? 0 : low / 128 * 128;
    const bool single = int64_t(high) < int64_t(firstKey) + 32 * windowWords;
    int memberStride = UnionWords, total = 0;
    if (!single) {
        for (int i = t; i < n * memberStride; i += threads) members[i] = 0;
        __syncthreads();
    }
    // A window bounds shared storage independently of the logical context.
    // Even an empty group executes once to initialize its output mask.
    for (int64_t start = firstKey; start <= max(firstKey,high); start += 32 * windowWords) {
        const int64_t limit = min(int64_t(high) + 1, start + 32 * windowWords);
        const int count = int((limit - start + 31) / 32);
        for (int i = t; i < count; i += threads) present[i] = 0;
        __syncthreads();
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < perThread; ++i) {
            if (held[i] >= start && held[i] < limit) {
                const int k = held[i] - start;
                atomicOr(present + k / 32,1u << (k % 32));
            }
        }
        __syncthreads();
        const int perLane = (count + threads - 1) / threads;
        const int begin = t * perLane, end = min(count,begin + perLane);
        int num = 0, before, unique;
        for (int i = begin; i < end; ++i) num += __popc(present[i]);
        Scan(scan).ExclusiveSum(num, before, unique);
        before += total;
        total += unique;
        const int tiles = max(1,(count + 3) / 4);
        if (adaptive && total * 3 >= tiles * 256) {
            if (!t) { lengths[group] = DenseRows; spans[group] = {int(start / 128),tiles}; }
            return;
        }
        for (int i = begin; i < end; ++i) {
            offset[i] = before;
            before += __popc(present[i]);
        }
        if (single) {
            memberStride = max(1, (total + 127) / 128) * 4;
            for (int i = t; i < n * memberStride; i += threads) members[i] = 0;
        }
        __syncthreads();
        int *sorted = positions + size_t(group) * positionStride;
        for (int w=t; w<count; w+=threads) {
            int slot = offset[w];
            for (uint32_t v = present[w]; v; v &= v-1)
                sorted[slot++] = start + w * 32 + __ffs(v) - 1;
        }
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < perThread; ++i) {
            if (held[i] >= start && held[i] < limit) {
                const int k = held[i] - start, w = k / 32;
                const int slot = offset[w] + __popc(present[w] & ((1u << (k % 32)) - 1));
                int row = (i * threads + t) / UnionKeys;
                atomicOr(members + row * memberStride + slot / 32,1u << (slot % 32));
            }
        }
        __syncthreads();
    }
    const int outWords = max(1, (total + 127) / 128) * 4;
    if (!t) lengths[group] = total;
    int row = t / 32, lane = t % 32;
    if (row < n) {
        uint32_t any = 0;
        for (int w = lane; w < outWords; w += 32) {
            uint32_t v = members[row * memberStride + w];
            bits[size_t(first + row) * maskStride + w] = v; any |= v;
        }
        int valid = __any_sync(0xffffffff,any != 0);
        if (!lane) bits[size_t(first + row) * maskStride + maskStride - 1] = valid;
    }
}

// A paired score selector already owns one exact logical bitmap per query.
// OR the 16 rows, scan each word once, then remap row membership into the
// compact order. No ordered TopK list or second dense-mask build is needed.
__global__ void BuildBitmapUnion(const uint32_t *input, int stride, int *positions,
        int *lengths, uint32_t *bits, TileSpan *spans, int rows,
        int positionStride, int maskStride, bool adaptive) {
    constexpr int threads = 512;
    using Scan = cub::BlockScan<int, threads>;
    __shared__ typename Scan::TempStorage storage;
    __shared__ int low, high;
    const int t = threadIdx.x, group = blockIdx.x, first = group * UnionRows;
    const int live = min(UnionRows, rows - first);
    if (!t) { low = stride - 1; high = 0; }
    __syncthreads();
    input += size_t(first) * stride;
    bits += size_t(first) * maskStride;
    positions += size_t(group) * positionStride;
    unsigned united = 0;
    if (t < stride - 1)
        for (int r = 0; r < live; ++r) united |= input[r * stride + t];
    int offset, total;
    Scan(storage).ExclusiveSum(__popc(united), offset, total);
    // One atomic per nonempty warp, independent of the number of live keys.
    unsigned occupied = __ballot_sync(0xffffffff, united != 0);
    if (!(t % 32) && occupied) {
        atomicMin(&low, t + __ffs(occupied) - 1);
        atomicMax(&high, t + 31 - __clz(occupied));
    }
    if (t < live) bits[t * maskStride + maskStride - 1] = input[t * stride + stride - 1];
    __syncthreads();
    const int tiles = max(1, high / 4 - low / 4 + 1);
    if (adaptive && total * 3 >= tiles * 256) {
        if (!t) { lengths[group] = DenseRows; spans[group] = {low / 4, tiles}; }
        return;
    }
    if (!t) lengths[group] = total;
    for (unsigned remaining = united; remaining; remaining &= remaining - 1)
        positions[offset++] = t * 32 + __ffs(remaining) - 1;
    __syncthreads();
    const int padded = max(128, (total + 127) / 128 * 128);
    for (int col = t; col - int(t % 32) < padded; col += threads) {
        int key = col < total ? positions[col] : 0;
        for (int r = 0; r < live; ++r) {
            bool selected = col < total && (input[r * stride + key / 32] & (1u << (key % 32)));
            unsigned word = __ballot_sync(0xffffffff, selected);
            if (!(t % 32)) bits[r * maskStride + col / 32] = word;
        }
    }
}

struct UnionMask {
    template<class Coord, class Tile, class P>
    CUTLASS_DEVICE int get_trip_count(const Coord &c, const Tile &, const P &p) {
        return max(1, (get<4>(p).lengths[int(get<0>(c))] + 127) / 128);
    }
    template<class C, class T, class P>
    CUTLASS_DEVICE int get_unmasked_trip_count(const C &, const T &, const P &) { return 0; }
    template<class C, class T, class P>
    CUTLASS_DEVICE int get_masked_trip_count(const C &c, const T &t, const P &p) { return get_trip_count(c,t,p); }
    template<class Acc, class Coords, class P>
    CUTLASS_DEVICE void apply_mask(Acc &a, const Coords &coords, const P &p) {
        int q = get<0>(coords(0));
        // The builder zero-pads the last 128 columns. Each softmax thread
        // owns this whole row fragment, so fetch its four mask words together.
        static_assert(decltype(size(a))::value == 128);
        uint4 masks = make_uint4(0,0,0,0);
        if (q < get<0>(p)) {
            int col = get<1>(coords(0));
            masks = *reinterpret_cast<const uint4 *>(get<4>(p).bits + size_t(q / Group) * get<4>(p).maskStride + col / 32);
        }
        if ((masks.x & masks.y & masks.z & masks.w) == ~0u) return;
        unsigned words[] = {masks.x, masks.y, masks.z, masks.w};
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < 128; ++i)
            if (!(words[i / 32] & (1u << (i % 32)))) a(i) = -INFINITY;
    }
};

// Lightweight 3-stage CpAsync(64 load threads) -> UMMA(1 warp) pipeline for the
// shared uneven [K(48KB), V(32KB), K(48KB)] 128 KB KV ring buffer.
struct UnionPipelineKV {
    static constexpr uint32_t Stages = 3;
    enum class ThreadCategory { NonParticipant, Producer, Consumer };
    struct Params {
        ThreadCategory role = ThreadCategory::NonParticipant;
        bool is_leader = false;
        uint32_t transaction_bytes = 0;
    };
    struct SharedStorage {
        alignas(16) uint64_t full[Stages];
        alignas(16) uint64_t empty[Stages];
    };
    using PipelineState = cutlass::PipelineState<Stages>;

    uint64_t *full_bar;
    uint64_t *empty_bar;

    template <class ClusterShape, class InitBar, class CalcMask>
    CUTLASS_DEVICE UnionPipelineKV(SharedStorage &storage, Params const &, ClusterShape, InitBar, CalcMask)
        : full_bar(storage.full), empty_bar(storage.empty) {
        if (threadIdx.x == 0) {
            CUTLASS_PRAGMA_UNROLL
            for (uint32_t s = 0; s < Stages; ++s) {
                uint32_t fb = cast_smem_ptr_to_uint(full_bar + s);
                uint32_t eb = cast_smem_ptr_to_uint(empty_bar + s);
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 64;" :: "r"(fb) : "memory");
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(eb) : "memory");
            }
        }
    }

    template <class ClusterShape>
    CUTLASS_DEVICE void init_masks(ClusterShape) {}

    CUTLASS_DEVICE static void wait_parity(uint64_t *bar, uint32_t phase) {
        uint32_t addr = cast_smem_ptr_to_uint(bar);
        asm volatile(
            "{\n"
            ".reg .pred P1;\n"
            "LAB_WAIT_KV_%=:\n"
            "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
            "@!P1 bra LAB_WAIT_KV_%=;\n"
            "}\n" :: "r"(addr), "r"(phase) : "memory");
    }

    CUTLASS_DEVICE void producer_acquire(int stage, uint32_t phase, bool is_key) {
        wait_parity(empty_bar + stage, phase);
        // Stage 0 K occupies [0..48KB], overlapping the previous stage 1 K at [32..80KB].
        if (is_key && stage == 0) {
            wait_parity(empty_bar + 1, phase);
        }
    }

    CUTLASS_DEVICE void producer_commit_cpasync(int stage) {
        uint32_t addr = cast_smem_ptr_to_uint(full_bar + stage);
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(addr) : "memory");
    }

    CUTLASS_DEVICE void producer_commit_sync(int stage) {
        uint32_t addr = cast_smem_ptr_to_uint(full_bar + stage);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(addr) : "memory");
    }

    CUTLASS_DEVICE void consumer_wait(int stage, uint32_t phase) {
        wait_parity(full_bar + stage, phase);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    }

    CUTLASS_DEVICE void consumer_release(int stage) {
        if (cute::elect_one_sync()) {
            uint32_t addr = cast_smem_ptr_to_uint(empty_bar + stage);
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                :: "r"(addr) : "memory");
        }
    }
};

struct UnionPipelineDummy {
    static constexpr uint32_t Stages = 1;
    enum class ThreadCategory { NonParticipant, Producer, Consumer };
    struct Params {
        ThreadCategory role = ThreadCategory::NonParticipant;
        bool is_leader = false;
        uint32_t transaction_bytes = 0;
    };
    struct SharedStorage { uint64_t pad; };
    using PipelineState = cutlass::PipelineState<1>;
    template <class ClusterShape, class InitBar, class CalcMask>
    CUTLASS_DEVICE UnionPipelineDummy(SharedStorage &, Params const &, ClusterShape, InitBar, CalcMask) {}
    template <class ClusterShape>
    CUTLASS_DEVICE void init_masks(ClusterShape) {}
};

using UnionBase = Sm100FmhaFwdMainloopTmaWarpspecialized<Element, float, float,
    Shape<_256,_128,_192>, Shape<_256,_128,_128>, StrideQ, StrideK, StrideV, UnionMask, Shape<_2,_1,_1>, 1, 0, true, true, false>;

struct UnionMainloop : UnionBase {
    using SmemLayoutK1 = decltype(unstageSmemLayout(typename CollectiveMmaQK::SmemLayoutB{}, Int<1>{}));
    using SmemLayoutV1 = decltype(unstageSmemLayout(typename CollectiveMmaPV::SmemLayoutB{}, Int<1>{}));
    static constexpr int kSmemKElems = cute::cosize_v<SmemLayoutK1>; // 128*192 = 24576
    static constexpr int kSmemVElems = cute::cosize_v<SmemLayoutV1>; // 128*128 = 16384
    static_assert(kSmemKElems == 24576 && kSmemVElems == 16384);

    struct TensorStorage {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>, 1024> smem_q;
        // 3-stage uneven [K(48KB), V(32KB), K(48KB)] = 128 KB (65536 BF16 elements).
        cute::array_aligned<Element, 2 * kSmemKElems + kSmemVElems, 1024> smem_kv;
    };

    using PipelineK = UnionPipelineKV;
    using PipelineV = UnionPipelineDummy;

    CUTLASS_DEVICE static constexpr int kv_stage_offset(int stage, uint32_t logical_phase) {
        return stage == 0 ? 0 : (stage == 2 ? (kSmemKElems + kSmemVElems) : (logical_phase == 0 ? kSmemKElems : kSmemVElems));
    }

    template <bool Value>
    CUTLASS_DEVICE void gather_kv(const UnionKV &u, int head, int posA, int posB,
            Element *smem_kv, PipelineK &pipe, typename PipelineK::PipelineState &state,
            int warp_slot, int lane, uint32_t swizzled_off0, uint32_t swizzled_off4) {
        constexpr int dim = Value ? ValueDim : QKDim;
        constexpr int cols = dim / 64;
        const int stage = state.index();
        const uint32_t prod_phase = state.phase();
        const uint32_t logical_phase = prod_phase ^ 1u;
        const int row_in_4 = lane >> 3;  // 0..3
        const int col_lane = lane & 7;   // 0..7

        pipe.producer_acquire(stage, prod_phase, !Value);

        // Warp 0 (warp_slot==0) owns rows [0..31] (posA) & [64..95] (posB).
        // Warp 1 (warp_slot==1) owns rows [32..63] (posA) & [96..127] (posB).
        // Base offset in bytes for this stage + warp half (0 or 32 rows = 4096 B).
        const uint32_t stage_base = cast_smem_ptr_to_uint(smem_kv + kv_stage_offset(stage, logical_phase))
                                    + uint32_t(warp_slot) * 4096u;
        const uint32_t base0 = stage_base + swizzled_off0;
        const uint32_t base4 = stage_base + swizzled_off4;

        if (u.staged) {
            const BF16 *srcBase = (Value ? u.stagedValue : u.stagedKey) + head * dim + col_lane * 8;
            const size_t rowStride = size_t(u.stagedHeads) * dim;
            // 8 groups of 4 rows in first 32 rows (posA), then 8 groups of 4 rows in +64 rows (posB).
            // Pairs of 4-row groups (even/odd) advance by +1024 B every 8 rows!
            CUTLASS_PRAGMA_UNROLL
            for (int half = 0; half < 2; ++half) {
                const int my_pos = (half == 0) ? posA : posB;
                const uint32_t half_off = uint32_t(half) * 8192u; // +64 rows = +8192 B
                CUTLASS_PRAGMA_UNROLL
                for (int step = 0; step < 4; ++step) {
                    const int p0 = __shfl_sync(0xffffffffu, my_pos, step * 8 + row_in_4);
                    const int p1 = __shfl_sync(0xffffffffu, my_pos, step * 8 + 4 + row_in_4);
                    const BF16 *g0 = srcBase + size_t(p0) * rowStride;
                    const BF16 *g1 = srcBase + size_t(p1) * rowStride;
                    const uint32_t d0 = base0 + half_off + uint32_t(step) * 1024u;
                    const uint32_t d1 = base4 + half_off + uint32_t(step) * 1024u;
                    CUTLASS_PRAGMA_UNROLL
                    for (int s = 0; s < cols; ++s) {
                        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" ::
                            "r"(d0 + uint32_t(s) * 16384u), "l"(g0 + s * 64) : "memory");
                        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;" ::
                            "r"(d1 + uint32_t(s) * 16384u), "l"(g1 + s * 64) : "memory");
                    }
                }
            }
            pipe.producer_commit_cpasync(stage);
        } else {
            for (int half = 0; half < 2; ++half) {
                const int my_pos = (half == 0) ? posA : posB;
                const uint32_t half_off = uint32_t(half) * 8192u;
                for (int step = 0; step < 4; ++step) {
                    const int p0 = __shfl_sync(0xffffffffu, my_pos, step * 8 + row_in_4);
                    const int p1 = __shfl_sync(0xffffffffu, my_pos, step * 8 + 4 + row_in_4);
                    auto r0 = Value ? u.value.Row(p0, u.kvHeads * ValueDim) : u.key.Row(p0, u.keyStride);
                    auto r1 = Value ? u.value.Row(p1, u.kvHeads * ValueDim) : u.key.Row(p1, u.keyStride);
                    const uint32_t d0 = base0 + half_off + uint32_t(step) * 1024u;
                    const uint32_t d1 = base4 + half_off + uint32_t(step) * 1024u;
                    CUTLASS_PRAGMA_UNROLL
                    for (int s = 0; s < cols; ++s) {
                        uint4 v0 = (r0 + head * dim + s * 64 + col_lane * 8).Load8();
                        uint4 v1 = (r1 + head * dim + s * 64 + col_lane * 8).Load8();
                        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::
                            "r"(d0 + uint32_t(s) * 16384u), "r"(v0.x), "r"(v0.y), "r"(v0.z), "r"(v0.w) : "memory");
                        asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" ::
                            "r"(d1 + uint32_t(s) * 16384u), "r"(v1.x), "r"(v1.y), "r"(v1.z), "r"(v1.w) : "memory");
                    }
                }
            }
            pipe.producer_commit_sync(stage);
        }
        ++state;
    }

    template<class C, class P, class PP>
    CUTLASS_DEVICE void load(const C &c, const P &p, const Params &params, const PP &original,
            TensorStorage &storage, PipelineQ &pq, typename PipelineQ::PipelineState &sq,
            PipelineK &pk, typename PipelineK::PipelineState &sk,
            PipelineV &, typename PipelineV::PipelineState &) {
        const auto &u = get<4>(original);
        const int group = get<0>(c), head = get<2,0>(c), live = u.lengths[group];
        const int warp = threadIdx.x / 32;
        const int warp_slot = (warp == ValueLoadWarp) ? 1 : 0;
        const int lane = threadIdx.x & 31;
        const int row_in_4 = lane >> 3;
        const int col_lane = lane & 7;
        // Closed-form SM100 Sw<3,4,3> 128B byte swizzle offset within an 8x64 BF16 atom:
        // row r (0..7), col_lane cl (0..7) -> r * 128 + ((cl ^ r) * 16).
        const uint32_t swizzled_off0 = uint32_t(row_in_4) * 128u + uint32_t(col_lane ^ row_in_4) * 16u;
        const uint32_t swizzled_off4 = uint32_t(row_in_4 + 4) * 128u + uint32_t(col_lane ^ (row_in_4 + 4)) * 16u;

        if (!warp_slot) {
            const auto &ld = params.load;
            auto mq = ld.tma_load_Q.get_tma_tensor(ld.layout_Q.shape());
            auto gq = get_local_tile_tensor(mq, select<0,2>(TileShapeQK{}), head, 0, get<0>(p));
            auto smQ = make_tensor(make_smem_ptr(storage.smem_q.data()), SmemLayoutQ{});
            auto g = typename CollectiveMmaQK::TiledMma{}.get_slice(0).partition_A(gq);
            auto partitions = tma_partition(ld.tma_load_Q, _0{}, Layout<_1>{}, group_modes<0,3>(smQ), group_modes<0,3>(g));
            auto loadQ = [&](int half) {
                pq.producer_acquire(sq);
                if (elect_one_sync()) copy(ld.tma_load_Q.with(*pq.producer_get_barrier(sq), 0),
                    get<0>(partitions)(_, 2 * group + half), get<1>(partitions)(_, sq.index()));
                ++sq;
            };
            loadQ(0);
            loadQ(1);
        }
        const int *ids = u.positions + size_t(group) * u.positionStride;
        const int tiles = max(1, (live + 127) / 128);
        const int base_lane = warp_slot * 32 + lane;
        int sA = base_lane, sB = base_lane + 64;
        int posA = sA < live ? ids[sA] : 0;
        int posB = sB < live ? ids[sB] : 0;
        for (int i = 0; i < tiles; ++i) {
            gather_kv<false>(u, head, posA, posB, storage.smem_kv.data(), pk, sk, warp_slot, lane, swizzled_off0, swizzled_off4);
            int nextA = 0, nextB = 0;
            if (i + 1 < tiles) {
                sA += 128; sB += 128;
                nextA = sA < live ? ids[sA] : 0;
                nextB = sB < live ? ids[sB] : 0;
            }
            gather_kv<true>(u, head, posA, posB, storage.smem_kv.data(), pk, sk, warp_slot, lane, swizzled_off0, swizzled_off4);
            posA = nextA; posB = nextB;
        }
    }

    template <class BlkCoord, class ProblemShape>
    CUTLASS_DEVICE void mma(BlkCoord const& blk_coord, Params const&,
                            ProblemShape const& problem_shape, TensorStorage& storage,
                            PipelineQ& pipeline_q,
                            typename PipelineQ::PipelineState& pipeline_q_consumer_state,
                            PipelineK& pipeline_kv,
                            typename PipelineK::PipelineState& pipeline_kv_consumer_state,
                            PipelineV&, typename PipelineV::PipelineState&,
                            PipelineS& pipeline_s0,
                            typename PipelineS::PipelineState& pipeline_s0_producer_state,
                            PipelineS& pipeline_s1,
                            typename PipelineS::PipelineState& pipeline_s1_producer_state,
                            PipelineO& pipeline_corr,
                            typename PipelineO::PipelineState& pipeline_corr_producer_state) {
        auto pipeline_q_release_state = pipeline_q_consumer_state;
        int mask_tile_count = Mask{}.get_trip_count(blk_coord, TileShape{}, problem_shape);

        typename CollectiveMmaQK::TiledMma mma_qk;
        ThrMMA thr_mma_qk = mma_qk.get_slice(0);
        typename CollectiveMmaPV::TiledMma mma_pv;
        TiledMMA mma_pv_ts = to_tiled_mma_sm100_ts(mma_pv);
        ThrMMA thr_mma_pv = mma_pv_ts.get_slice(0);

        Tensor sQ = make_tensor(make_smem_ptr(storage.smem_q.data()), SmemLayoutQ{});
        Tensor tSrQ = thr_mma_qk.make_fragment_A(sQ);

        Tensor tStS = partition_fragment_C(mma_qk, select<0, 1>(TileShapeQK{}));
        Tensor tOtO = partition_fragment_C(mma_pv_ts, select<0, 1>(TileShapePV{}));
        Tensor tStS0 = tStS; tStS0.data() = tStS.data().get() + uint32_t(TmemAllocation::S0);
        Tensor tStS1 = tStS; tStS1.data() = tStS.data().get() + uint32_t(TmemAllocation::S1);
        Tensor tOtO0 = tOtO; tOtO0.data() = tOtO.data().get() + uint32_t(TmemAllocation::O0);
        Tensor tOtO1 = tOtO; tOtO1.data() = tOtO.data().get() + uint32_t(TmemAllocation::O1);

        Tensor sP = make_tensor(make_smem_ptr((Element*)nullptr), typename CollectiveMmaPV::SmemLayoutA{});
        Tensor tOrP = thr_mma_pv.make_fragment_A(sP)(_, _, _, _0{});
        Tensor tOrP0 = tOrP; tOrP0.data() = tOrP0.data().get() + uint32_t(TmemAllocation::P0);
        Tensor tOrP1 = tOrP; tOrP1.data() = tOrP1.data().get() + uint32_t(TmemAllocation::P1);

        auto make_K = [&](int stage, uint32_t phase) {
            Tensor sK1 = make_tensor(make_smem_ptr(storage.smem_kv.data() + kv_stage_offset(stage, phase)), SmemLayoutK1{});
            return thr_mma_qk.make_fragment_B(sK1)(_, _, _, _0{});
        };
        auto make_V = [&](int stage, uint32_t phase) {
            Tensor sV1 = make_tensor(make_smem_ptr(storage.smem_kv.data() + kv_stage_offset(stage, phase)), SmemLayoutV1{});
            return thr_mma_pv.make_fragment_B(sV1)(_, _, _, _0{});
        };

        // Wait Q0
        int q_index = pipeline_q_consumer_state.index();
        pipeline_q.consumer_wait(pipeline_q_consumer_state);
        ++pipeline_q_consumer_state;
        Tensor tSrQ0 = tSrQ(_, _, _, q_index);

        // Wait K0
        int k_stage = pipeline_kv_consumer_state.index();
        uint32_t k_phase = pipeline_kv_consumer_state.phase();
        pipeline_kv.consumer_wait(k_stage, k_phase);
        ++pipeline_kv_consumer_state;
        auto tSrK_cur = make_K(k_stage, k_phase);

        // Q0 * K0 -> S0
        pipeline_s0.producer_acquire(pipeline_s0_producer_state);
        gemm_zero_acc(mma_qk, tSrQ0, tSrK_cur, tStS0);
        pipeline_s0.producer_commit(pipeline_s0_producer_state);
        ++pipeline_s0_producer_state;

        // Wait Q1
        q_index = pipeline_q_consumer_state.index();
        pipeline_q.consumer_wait(pipeline_q_consumer_state);
        ++pipeline_q_consumer_state;
        Tensor tSrQ1 = tSrQ(_, _, _, q_index);

        // Q1 * K0 -> S1
        pipeline_s1.producer_acquire(pipeline_s1_producer_state);
        gemm_zero_acc(mma_qk, tSrQ1, tSrK_cur, tStS1);
        pipeline_s1.producer_commit(pipeline_s1_producer_state);
        ++pipeline_s1_producer_state;

        // Release K0
        pipeline_kv.consumer_release(k_stage);

        // Wait V0
        int v_stage = pipeline_kv_consumer_state.index();
        uint32_t v_phase = pipeline_kv_consumer_state.phase();
        pipeline_kv.consumer_wait(v_stage, v_phase);
        ++pipeline_kv_consumer_state;

        // P0 * V0 -> O0 (zero-init O0)
        pipeline_corr.producer_acquire(pipeline_corr_producer_state);
        pipeline_s0.producer_acquire(pipeline_s0_producer_state);
        gemm_zero_acc(mma_pv_ts, tOrP0, make_V(v_stage, v_phase), tOtO0);
        pipeline_corr.producer_commit(pipeline_corr_producer_state);
        ++pipeline_corr_producer_state;

        // Main loop: first O1 write (P1 * V0) must ALSO zero-init TMEM O1!
        bool o1_first = true;
        mask_tile_count -= 1;
        CUTLASS_PRAGMA_NO_UNROLL
        for (; mask_tile_count > 0; mask_tile_count -= 1) {
            // Wait Ki
            k_stage = pipeline_kv_consumer_state.index();
            k_phase = pipeline_kv_consumer_state.phase();
            pipeline_kv.consumer_wait(k_stage, k_phase);
            ++pipeline_kv_consumer_state;
            auto tSrK_i = make_K(k_stage, k_phase);

            // Q0 * Ki -> S0
            gemm_zero_acc(mma_qk, tSrQ0, tSrK_i, tStS0);
            pipeline_s0.producer_commit(pipeline_s0_producer_state);
            ++pipeline_s0_producer_state;

            // P1 * V(i-1) -> O1
            pipeline_corr.producer_acquire(pipeline_corr_producer_state);
            pipeline_s1.producer_acquire(pipeline_s1_producer_state);
            if (o1_first) {
                gemm_zero_acc(mma_pv_ts, tOrP1, make_V(v_stage, v_phase), tOtO1);
                o1_first = false;
            } else {
                gemm_reset_zero_acc(mma_pv_ts, tOrP1, make_V(v_stage, v_phase), tOtO1);
            }
            pipeline_corr.producer_commit(pipeline_corr_producer_state);
            ++pipeline_corr_producer_state;

            // Release V(i-1)
            pipeline_kv.consumer_release(v_stage);

            // Q1 * Ki -> S1
            gemm_zero_acc(mma_qk, tSrQ1, tSrK_i, tStS1);
            pipeline_s1.producer_commit(pipeline_s1_producer_state);
            ++pipeline_s1_producer_state;

            // Release Ki
            pipeline_kv.consumer_release(k_stage);

            // Wait Vi
            v_stage = pipeline_kv_consumer_state.index();
            v_phase = pipeline_kv_consumer_state.phase();
            pipeline_kv.consumer_wait(v_stage, v_phase);
            ++pipeline_kv_consumer_state;

            // P0 * Vi -> O0 (accumulates into O0)
            pipeline_corr.producer_acquire(pipeline_corr_producer_state);
            pipeline_s0.producer_acquire(pipeline_s0_producer_state);
            gemm_reset_zero_acc(mma_pv_ts, tOrP0, make_V(v_stage, v_phase), tOtO0);
            pipeline_corr.producer_commit(pipeline_corr_producer_state);
            ++pipeline_corr_producer_state;
        }

        // Release Q0, Q1
        pipeline_q.consumer_release(pipeline_q_release_state);
        ++pipeline_q_release_state;
        pipeline_q.consumer_release(pipeline_q_release_state);
        ++pipeline_q_release_state;

        // P1 * V(last) -> O1
        pipeline_corr.producer_acquire(pipeline_corr_producer_state);
        pipeline_s1.producer_acquire(pipeline_s1_producer_state);
        if (o1_first) {
            gemm_zero_acc(mma_pv_ts, tOrP1, make_V(v_stage, v_phase), tOtO1);
        } else {
            gemm_reset_zero_acc(mma_pv_ts, tOrP1, make_V(v_stage, v_phase), tOtO1);
        }
        pipeline_corr.producer_commit(pipeline_corr_producer_state);
        ++pipeline_corr_producer_state;

        // Release V(last)
        pipeline_kv.consumer_release(v_stage);

        // Final softmax signals
        pipeline_s0.producer_commit(pipeline_s0_producer_state);
        ++pipeline_s0_producer_state;
        pipeline_s1.producer_commit(pipeline_s1_producer_state);
        ++pipeline_s1_producer_state;
    }
};
}
