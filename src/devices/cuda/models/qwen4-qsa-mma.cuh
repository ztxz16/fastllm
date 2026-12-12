// Included in fastllm_qsa_batch after the shared request and geometry types.
#pragma once

// Native SM80+ FP16 Tensor Core split-K sparse paged GQA attention + 8-warp split-parallel MergeGate.
__device__ __forceinline__ uint32_t QsaSmemAddr(const void *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
#else
    return 0;
#endif
}
__device__ __forceinline__ void QsaCpAsync16(void *smemPtr, const void *gmemPtr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t saddr = QsaSmemAddr(smemPtr);
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmemPtr) : "memory");
    } else {
        *reinterpret_cast<uint4*>(smemPtr) = make_uint4(0, 0, 0, 0);
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    *reinterpret_cast<uint4*>(smemPtr) = pred ? __ldg(reinterpret_cast<const uint4*>(gmemPtr)) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void QsaMma16x8x16(
        float &c0, float &c1, float &c2, float &c3,
        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
        uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%7, %8}, {%9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(b0), "r"(a2), "r"(a3), "r"(b1));
#endif
}
__device__ __forceinline__ int QsaSwizzle8(int r, int col8) { return col8 ^ (r & 7); }

template<int D, int H, int Chunk, class Batch = Requests, int Packed = 0, typename T = half>
__global__ __launch_bounds__(128)
void AttentionTC(Batch batch, Geometry g, const T * __restrict__ query,
        const int32_t * __restrict__ indices, float * __restrict__ partialO,
        float2 * __restrict__ partialML, int firstRow) {
    using E = QsaElem<T>;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    static_assert(D == 128 || D == 256, "D must be 128 or 256");
    static_assert(H == 8 || H == 16, "H must be 8 or 16");
    static_assert(Chunk % 16 == 0 && Chunk <= 128, "Chunk 16..128");
    constexpr int WARPS = 4;
    constexpr int D_PER_WARP = D / WARPS;
    constexpr int K_STEPS = D_PER_WARP / 16;
    constexpr int N_TILES = H / 8;
    constexpr int T_TILES = Chunk / 16;

    const int chunk = blockIdx.x;
    const int row = firstRow + blockIdx.y;
    const Request &r = batch.Find(row);
    const int groups = g.heads / g.keyHeads;
    const int headTiles = (groups + H - 1) / H;
    const int kvh = blockIdx.z / headTiles;
    const int firstHead = (blockIdx.z % headTiles) * H;
    const int activeHeads = min(H, groups - firstHead);
    const int width = g.budget + g.ratio - 1;
    const int splits = (width + Chunk - 1) / Chunk;
    const int token = row - r.start;
    const int length = r.meta[0] + token + 1;
    const bool validRow = !r.valid || token < *r.valid;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int tidInGroup = lane & 3;

    using Stored = std::conditional_t<Packed != 0, uint8_t, T>;
    using Row = std::conditional_t<Packed == 2, Qwen4CacheAddress::PackedRow, const Stored *>;
    __shared__ Row kPtr[Chunk];
    __shared__ Row vPtr[Chunk];
    __shared__ int validMask[Chunk];
    bool valid = false;

    // The selector emits the chosen full blocks followed by the partial
    // block. No more than length indices can be live, even in a wide graph.
    if (!validRow || chunk * Chunk >= length) {
        if (tid < activeHeads) {
            const int gh = kvh * groups + firstHead + tid;
            partialML[(uint64_t(row) * g.heads + gh) * splits + chunk] = make_float2(-FLT_MAX, 0.0f);
        }
        return;
    }
    if (tid < Chunk) {
        const int idxPos = chunk * Chunk + tid;
        const int id = idxPos < width ? indices[uint64_t(row) * width + idxPos] : -1;
        if (id >= 0 && id < length && r.address.OwnsToken(id)) {
            validMask[tid] = 1;
            if constexpr (Packed == 2) {
                kPtr[tid] = r.address.ReadFp4Row(false, r.key, kvh, id, r.keyStride);
                vPtr[tid] = r.address.ReadFp4Row(true, r.value, kvh, id, r.valueStride);
            } else {
                kPtr[tid] = r.address.Read(false, reinterpret_cast<const Stored *>(r.key), kvh, id, r.keyStride);
                vPtr[tid] = r.address.Read(true, reinterpret_cast<const Stored *>(r.value), kvh, id, r.valueStride);
            }
            valid = true;
        } else {
            validMask[tid] = 0;
            kPtr[tid] = {};
            vPtr[tid] = {};
        }
    }

    if (!__syncthreads_or(valid)) {
        if (tid < activeHeads) {
            const int gh = kvh * groups + firstHead + tid;
            partialML[(uint64_t(row) * g.heads + gh) * splits + chunk] = make_float2(-FLT_MAX, 0.0f);
        }
        return;
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    constexpr int KV_BUFS = (H <= 8) ? 1 : 2;
#else
    constexpr int KV_BUFS = 2;
#endif
    __shared__ __align__(16) uint4 sKV[KV_BUFS][16][D / 8];
    __shared__ float sRed[WARPS][16][H];
    __shared__ float sScores[H][Chunk];
    __shared__ T     sProb[H][Chunk];

    auto loadTile = [&](const Row *ptrs, int tBase, int buf) {
        constexpr int TOTAL_VECS = 16 * (D / 8);
        constexpr int COLS8 = D / 8;
#pragma unroll
        for (int idx = tid; idx < TOTAL_VECS; idx += 128) {
            const int rr = idx / COLS8;
            const int c8 = idx % COLS8;
            const int t = tBase + rr;
            const Row base = ptrs[t];
            auto &dst = sKV[buf][rr][QsaSwizzle8(rr, c8)];
            if constexpr (Packed == 2) dst = base.data ? base.Load8(c8 * 8) : make_uint4(0, 0, 0, 0);
            else if constexpr (Packed == 1) dst = base ? Qwen4Fp8Load8(base, c8 * 8) : make_uint4(0, 0, 0, 0);
            else QsaCpAsync16(&dst, base ? base + c8 * 8 : nullptr, base != nullptr);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if constexpr (!Packed) asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
    };

    if constexpr (KV_BUFS == 2) {
        loadTile(kPtr, 0, 0);
    }

    uint32_t qFrag[N_TILES][K_STEPS][2];
    const int dWarpBase = warp * D_PER_WARP;
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int h = nt * 8 + groupID;
        const T *qPtr = (h < activeHeads)
            ? query + (uint64_t(row) * g.heads + kvh * groups + firstHead + h) * D + dWarpBase : nullptr;
#pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            if (qPtr) {
                const int d0 = ks * 16 + tidInGroup * 2;
                qFrag[nt][ks][0] = *reinterpret_cast<const uint32_t*>(qPtr + d0);
                qFrag[nt][ks][1] = *reinterpret_cast<const uint32_t*>(qPtr + d0 + 8);
            } else {
                qFrag[nt][ks][0] = 0u; qFrag[nt][ks][1] = 0u;
            }
        }
    }

    const float scale = rsqrtf(float(D));

#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) {
        const int buf = (KV_BUFS == 2) ? (tt & 1) : 0;
        if constexpr (KV_BUFS == 1) {
            loadTile(kPtr, tt * 16, 0);
        } else if (tt + 1 < T_TILES) {
            loadTile(kPtr, (tt + 1) * 16, buf ^ 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (!Packed) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
        } else {
            loadTile(vPtr, 0, buf ^ 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (!Packed) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
        }
        __syncthreads();

        float acc[N_TILES][4];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

        const int ldRow = lane & 15;
        const int ldColHalf = lane >> 4;
#pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            const int c8 = (dWarpBase + ks * 16) / 8 + ldColHalf;
            uint32_t a0, a1, a2, a3;
            uint32_t saddr = QsaSmemAddr(&sKV[buf][ldRow][QsaSwizzle8(ldRow, c8)]);
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(saddr));
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                E::Mma16x8x16(acc[nt], a0, a1, a2, a3, qFrag[nt][ks][0], qFrag[nt][ks][1]);
            }
        }

#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int h0 = nt * 8 + tidInGroup * 2;
            sRed[warp][groupID][h0] = acc[nt][0]; sRed[warp][groupID][h0 + 1] = acc[nt][1];
            sRed[warp][groupID + 8][h0] = acc[nt][2]; sRed[warp][groupID + 8][h0 + 1] = acc[nt][3];
        }
        __syncthreads();

#pragma unroll
        for (int idx = tid; idx < 16 * H; idx += 128) {
            const int tLocal = idx / H, h = idx % H, t = tt * 16 + tLocal;
            float s = sRed[0][tLocal][h] + sRed[1][tLocal][h] + sRed[2][tLocal][h] + sRed[3][tLocal][h];
            sScores[h][t] = validMask[t] ? (s * scale) : -FLT_MAX;
        }
    }

    __syncthreads();
    for (int h = warp; h < H; h += WARPS) {
        float maximum = -FLT_MAX;
#pragma unroll
        for (int c = lane; c < Chunk; c += 32) maximum = fmaxf(maximum, sScores[h][c]);
        maximum = Max(maximum);
        float sum = 0.0f;
#pragma unroll
        for (int c = lane; c < Chunk; c += 32) {
            const float p = (validMask[c] && h < activeHeads && maximum > -FLT_MAX * 0.5f)
                ? __expf(sScores[h][c] - maximum) : 0.0f;
            sProb[h][c] = E::FromFloat(p);
            sum += p;
        }
        sum = Sum(sum);
        if (lane == 0 && h < activeHeads) {
            const int gh = kvh * groups + firstHead + h;
            partialML[(uint64_t(row) * g.heads + gh) * splits + chunk] = make_float2(maximum, sum);
        }
    }

    constexpr int M_TILES = D_PER_WARP / 16;
    float outAcc[M_TILES][N_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt)
            outAcc[mt][nt][0] = outAcc[mt][nt][1] = outAcc[mt][nt][2] = outAcc[mt][nt][3] = 0.f;

    const int vBuf0 = (KV_BUFS == 2) ? (T_TILES & 1) : 0;
    const int vtRow = ((lane >> 4) << 3) + (lane & 7);
    const int vtColHalf = (lane >> 3) & 1;

#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) {
        const int buf = (KV_BUFS == 2) ? ((vBuf0 + tt) & 1) : 0;
        if constexpr (KV_BUFS == 1) {
            loadTile(vPtr, tt * 16, 0);
        } else if (tt + 1 < T_TILES) {
            loadTile(vPtr, (tt + 1) * 16, buf ^ 1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (!Packed) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
        } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (!Packed) asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
        }
        __syncthreads();

        uint32_t pFrag[N_TILES][2];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int h = nt * 8 + groupID;
            const int t0 = tt * 16 + tidInGroup * 2;
            pFrag[nt][0] = *reinterpret_cast<const uint32_t*>(&sProb[h][t0]);
            pFrag[nt][1] = *reinterpret_cast<const uint32_t*>(&sProb[h][t0 + 8]);
        }

#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int c8 = (dWarpBase + mt * 16) / 8 + vtColHalf;
            uint32_t a0, a1, a2, a3;
            uint32_t saddr = QsaSmemAddr(&sKV[buf][vtRow][QsaSwizzle8(vtRow, c8)]);
            asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(saddr));
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                E::Mma16x8x16(outAcc[mt][nt], a0, a1, a2, a3, pFrag[nt][0], pFrag[nt][1]);
            }
        }
        if (tt + 1 < T_TILES) __syncthreads();
    }

    __syncthreads();
    float (*sOut)[D] = reinterpret_cast<float (*)[D]>(&sKV[0][0][0]);
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int d0 = dWarpBase + mt * 16;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int h0 = nt * 8 + tidInGroup * 2;
            sOut[h0][d0 + groupID] = outAcc[mt][nt][0];
            sOut[h0 + 1][d0 + groupID] = outAcc[mt][nt][1];
            sOut[h0][d0 + groupID + 8] = outAcc[mt][nt][2];
            sOut[h0 + 1][d0 + groupID + 8] = outAcc[mt][nt][3];
        }
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    cudaTriggerProgrammaticLaunchCompletion();
#endif

    const int totalFloat4 = activeHeads * (D / 4);
    for (int idx = tid; idx < totalFloat4; idx += 128) {
        const int h = idx / (D / 4), d4 = idx % (D / 4);
        const int gh = kvh * groups + firstHead + h;
        float *dst = partialO + ((uint64_t(row) * g.heads + gh) * splits + chunk) * D;
        reinterpret_cast<float4*>(dst)[d4] = reinterpret_cast<const float4*>(&sOut[h][0])[d4];
    }
#endif
}

template<int D, int Chunk, bool PDL = false, typename T = half>
__global__ __launch_bounds__(256)
void MergeGateVec4Kernel(Geometry g, const float * __restrict__ partialO,
        const float2 * __restrict__ partialML, const T * __restrict__ qgate,
        T * __restrict__ output, int firstRow) {
    using E = QsaElem<T>;
    using Vec2 = typename E::Vec2;
    static_assert(D == 256 || D == 128);
    constexpr int D4 = D / 4;
    constexpr int GROUPS = 256 / D4;
    const int row = firstRow + blockIdx.y;
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = tid / D4;
    const int d4 = tid - grp * D4;
    const int splits = (g.budget + g.ratio - 2 + Chunk) / Chunk;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaGridDependencySynchronize();
#endif

    __shared__ float sW[128];
    __shared__ float sInvSum;
    __shared__ float4 sAcc[GROUPS][D4];

    const float2 *mlBase = partialML + (uint64_t(row) * g.heads + head) * splits;
    if (warp == 0) {
        float mLocal[4], lLocal[4];
        float mx = -FLT_MAX;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int c = p * 32 + lane;
            if (c < splits) {
                const float2 ml = mlBase[c];
                mLocal[p] = ml.x; lLocal[p] = ml.y;
                mx = fmaxf(mx, ml.x);
            } else {
                mLocal[p] = -FLT_MAX; lLocal[p] = 0.0f;
            }
        }
        mx = Max(mx);
        float sum = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int c = p * 32 + lane;
            if (c < splits) {
                const float w = (mLocal[p] > -FLT_MAX * 0.5f) ? __expf(mLocal[p] - mx) : 0.0f;
                sW[c] = w;
                sum = fmaf(lLocal[p], w, sum);
            }
        }
        sum = Sum(sum);
        if (lane == 0) sInvSum = sum > 0.0f ? (1.0f / sum) : 0.0f;
    }
    __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif

    const float4 *oBase = reinterpret_cast<const float4 *>(partialO + (uint64_t(row) * g.heads + head) * splits * D);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int c = grp; c < splits; c += GROUPS) {
        const float w = sW[c];
        if (w != 0.0f) {
            const float4 ov = oBase[uint64_t(c) * D4 + d4];
            acc.x = fmaf(ov.x, w, acc.x);
            acc.y = fmaf(ov.y, w, acc.y);
            acc.z = fmaf(ov.z, w, acc.z);
            acc.w = fmaf(ov.w, w, acc.w);
        }
    }
    sAcc[grp][d4] = acc;
    __syncthreads();

    if (grp == 0) {
        float4 tot = sAcc[0][d4];
#pragma unroll
        for (int k = 1; k < GROUPS; ++k) {
            const float4 v = sAcc[k][d4];
            tot.x += v.x; tot.y += v.y; tot.z += v.z; tot.w += v.w;
        }
        const float inv = sInvSum;
        const int d = d4 * 4;
        const T *gPtr = qgate + (uint64_t(row) * g.heads + head) * 2 * D + D + d;
        T *oPtr = output + (uint64_t(row) * g.heads + head) * D + d;
        const Vec2 g01 = *reinterpret_cast<const Vec2 *>(gPtr);
        const Vec2 g23 = *reinterpret_cast<const Vec2 *>(gPtr + 2);
        const T o0 = Qwen4AttentionGate(E::FromFloat(tot.x * inv), E::Lo(g01));
        const T o1 = Qwen4AttentionGate(E::FromFloat(tot.y * inv), E::Hi(g01));
        const T o2 = Qwen4AttentionGate(E::FromFloat(tot.z * inv), E::Lo(g23));
        const T o3 = Qwen4AttentionGate(E::FromFloat(tot.w * inv), E::Hi(g23));
        *reinterpret_cast<Vec2 *>(oPtr) = E::MakeVec2(o0, o1);
        *reinterpret_cast<Vec2 *>(oPtr + 2) = E::MakeVec2(o2, o3);
    }
}

// M13-E: Split-K merge for Pair-Split-KV decode/verify: outputs normalized localO [rows, heads, D] FP16
// and natural-exp localML [rows, heads] float2{mx, sum} without applying gate yet.
template<int D, int Chunk>
__global__ __launch_bounds__(256)
void MergeLocalMLVec4Kernel(Geometry g, const float * __restrict__ partialO,
        const float2 * __restrict__ partialML, half * __restrict__ localO,
        float2 * __restrict__ localML, int firstRow) {
    static_assert(D == 256 || D == 128);
    constexpr int D4 = D / 4;
    constexpr int GROUPS = 256 / D4;
    const int row = firstRow + blockIdx.y;
    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = tid / D4;
    const int d4 = tid - grp * D4;
    const int splits = (g.budget + g.ratio - 2 + Chunk) / Chunk;

    __shared__ float sW[128];
    __shared__ float sInvSum;
    __shared__ float4 sAcc[GROUPS][D4];

    const float2 *mlBase = partialML + (uint64_t(row) * g.heads + head) * splits;
    if (warp == 0) {
        float mLocal[4], lLocal[4];
        float mx = -FLT_MAX;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int c = p * 32 + lane;
            if (c < splits) {
                const float2 ml = mlBase[c];
                mLocal[p] = ml.x; lLocal[p] = ml.y;
                mx = fmaxf(mx, ml.x);
            } else {
                mLocal[p] = -FLT_MAX; lLocal[p] = 0.0f;
            }
        }
        mx = Max(mx);
        float sum = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int c = p * 32 + lane;
            if (c < splits) {
                const float w = (mLocal[p] > -FLT_MAX * 0.5f) ? __expf(mLocal[p] - mx) : 0.0f;
                sW[c] = w;
                sum = fmaf(lLocal[p], w, sum);
            }
        }
        sum = Sum(sum);
        if (lane == 0) {
            sInvSum = sum > 0.0f ? (1.0f / sum) : 0.0f;
            localML[uint64_t(row) * g.heads + head] = make_float2(mx, sum);
        }
    }
    __syncthreads();

    const float4 *oBase = reinterpret_cast<const float4 *>(partialO + (uint64_t(row) * g.heads + head) * splits * D);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int c = grp; c < splits; c += GROUPS) {
        const float w = sW[c];
        if (w != 0.0f) {
            const float4 ov = oBase[uint64_t(c) * D4 + d4];
            acc.x = fmaf(ov.x, w, acc.x);
            acc.y = fmaf(ov.y, w, acc.y);
            acc.z = fmaf(ov.z, w, acc.z);
            acc.w = fmaf(ov.w, w, acc.w);
        }
    }
    sAcc[grp][d4] = acc;
    __syncthreads();

    if (grp == 0) {
        float4 tot = sAcc[0][d4];
#pragma unroll
        for (int k = 1; k < GROUPS; ++k) {
            const float4 v = sAcc[k][d4];
            tot.x += v.x; tot.y += v.y; tot.z += v.z; tot.w += v.w;
        }
        const float inv = sInvSum;
        half *oPtr = localO + (uint64_t(row) * g.heads + head) * D + d4 * 4;
        *reinterpret_cast<half2 *>(oPtr) = __floats2half2_rn(tot.x * inv, tot.y * inv);
        *reinterpret_cast<half2 *>(oPtr + 2) = __floats2half2_rn(tot.z * inv, tot.w * inv);
    }
}

template<int D, int Chunk, typename T = half>
__global__ __launch_bounds__(256)
void MergeGateParallel(Geometry g, const float * __restrict__ partialO,
        const float2 * __restrict__ partialML, const T * __restrict__ qgate,
        T * __restrict__ output, int firstRow) {
    using E = QsaElem<T>;
    constexpr int D_SPLITS = D / 32;
    constexpr int WARPS = 8;
    const int row = firstRow + blockIdx.y;
    const int head = blockIdx.x / D_SPLITS;
    const int dSplit = blockIdx.x % D_SPLITS;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = dSplit * 32 + lane;
    const int splits = (g.budget + g.ratio - 2 + Chunk) / Chunk;

    __shared__ float sW[128];
    __shared__ float sInvSum;
    __shared__ float sAcc[WARPS][32];

    const float2 *mlBase = partialML + (uint64_t(row) * g.heads + head) * splits;
    if (warp == 0) {
        float mLocal[4], lLocal[4];
        float mx = -FLT_MAX;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int c = p * 32 + lane;
            if (c < splits) {
                const float2 ml = mlBase[c];
                mLocal[p] = ml.x; lLocal[p] = ml.y;
                mx = fmaxf(mx, ml.x);
            } else {
                mLocal[p] = -FLT_MAX; lLocal[p] = 0.0f;
            }
        }
        mx = Max(mx);
        float sum = 0.0f;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int c = p * 32 + lane;
            if (c < splits) {
                const float w = (mLocal[p] > -FLT_MAX * 0.5f) ? __expf(mLocal[p] - mx) : 0.0f;
                sW[c] = w;
                sum = fmaf(lLocal[p], w, sum);
            }
        }
        sum = Sum(sum);
        if (lane == 0) sInvSum = sum > 0.0f ? (1.0f / sum) : 0.0f;
    }
    __syncthreads();

    const float *oBase = partialO + (uint64_t(row) * g.heads + head) * splits * D + d;
    float acc = 0.0f;
    for (int c = warp; c < splits; c += WARPS) {
        const float w = sW[c];
        if (w != 0.0f) acc = fmaf(oBase[uint64_t(c) * D], w, acc);
    }
    sAcc[warp][lane] = acc;
    __syncthreads();

    if (warp == 0) {
        const float total = sAcc[0][lane] + sAcc[1][lane] + sAcc[2][lane] + sAcc[3][lane]
                          + sAcc[4][lane] + sAcc[5][lane] + sAcc[6][lane] + sAcc[7][lane];
        const T context = E::FromFloat(total * sInvSum);
        const T gate = qgate[(uint64_t(row) * g.heads + head) * 2 * D + D + d];
        output[(uint64_t(row) * g.heads + head) * D + d] = Qwen4AttentionGate(context, gate);
    }
}
