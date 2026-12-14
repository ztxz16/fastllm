// Included in fastllm_qsa_batch after the shared request and geometry types.
#pragma once

// Native SM80+ FP16 Tensor Core split-K sparse paged GQA attention + 8-warp split-parallel MergeGate.
__device__ __forceinline__ uint32_t QsaSmemAddr(const void *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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
#endif
}
__device__ __forceinline__ int QsaSwizzle8(int r, int col8) { return col8 ^ (r & 7); }

template<int D, int H, int Chunk, class Batch = Requests, int Packed = 0, typename T = half>
__device__ __forceinline__
void AttentionPartialsTC(Batch batch, Geometry g, const T * __restrict__ query,
        const int32_t * __restrict__ indices, float * __restrict__ partialO,
        float2 * __restrict__ partialML, int firstRow) {
    using E = QsaElem<T>;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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
        if (id >= 0 && id < length) {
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

    __shared__ __align__(16) uint4 sKV[2][16][D / 8];
    constexpr bool warpKV = __CUDA_ARCH__ == 1200 && D == 256 && H == 8 && Chunk == 128 &&
                            Packed == 0 && std::is_same_v<T, half>;
    // With eight heads each warp stores four adjacent scores per head.
    // Skew rows by four FP32 values to spread these stores across all 32 banks.
    constexpr int adaPad = __CUDA_ARCH__ == 890 ? 1 : 0;
    __shared__ float sRed[WARPS][16][H + adaPad];
    __shared__ float sScores[H][Chunk + (warpKV ? 4 : adaPad)];
    __shared__ T     sProb[H][Chunk + (warpKV ? 8 : 8 * adaPad)];

    auto loadTile = [&](const Row *ptrs, int tBase, int buf) {
        constexpr int TOTAL_VECS = 16 * (D / 8);
        constexpr int COLS8 = D / 8;
#pragma unroll
        for (int idx = tid; idx < TOTAL_VECS; idx += 128) {
            // Each SM120 warp copies the same 64 columns that its ldmatrix
            // consumes, with eight lanes per 128-byte segment.
            const int rr = warpKV ? (idx / 128) * 4 + lane / 8 : idx / COLS8;
            const int c8 = warpKV ? warp * 8 + lane % 8 : idx % COLS8;
            const int t = tBase + rr;
            const Row base = ptrs[t];
            auto &dst = sKV[buf][rr][QsaSwizzle8(rr, c8)];
            if constexpr (Packed == 2) dst = base.data ? base.Load8(c8 * 8) : make_uint4(0, 0, 0, 0);
            else if constexpr (Packed == 1) dst = base ? Qwen4Fp8Load8(base, c8 * 8) : make_uint4(0, 0, 0, 0);
            else QsaCpAsync16(&dst, base ? base + c8 * 8 : nullptr, base != nullptr);
        }
        if constexpr (!Packed) asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    loadTile(kPtr, 0, 0);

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
        const int buf = tt & 1;
        if (tt + 1 < T_TILES) {
            loadTile(kPtr, (tt + 1) * 16, buf ^ 1);
            if constexpr (!Packed) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            loadTile(vPtr, 0, buf ^ 1);
            if constexpr (!Packed) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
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

    const int vBuf0 = T_TILES & 1;
    const int vtRow = ((lane >> 4) << 3) + (lane & 7);
    const int vtColHalf = (lane >> 3) & 1;

#pragma unroll
    for (int tt = 0; tt < T_TILES; ++tt) {
        const int buf = (vBuf0 + tt) & 1;
        if (tt + 1 < T_TILES) {
            loadTile(vPtr, (tt + 1) * 16, buf ^ 1);
            if constexpr (!Packed) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            if constexpr (!Packed) asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        // The first tile needs all warps' probabilities. Later V tiles are
        // warp-local, including the barrier before reusing a buffer.
        if (warpKV && tt != 0) __syncwarp();
        else __syncthreads();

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
        if (tt + 1 < T_TILES) {
            if constexpr (warpKV) __syncwarp();
            else __syncthreads();
        }
    }

    __syncthreads();
    constexpr int outPad = warpKV ? 8 : 4 * adaPad;
    constexpr int OUT_STRIDE = H * (D + outPad) * sizeof(float) <= sizeof(sKV) ? D + outPad : D;
    float (*sOut)[OUT_STRIDE] = reinterpret_cast<float (*)[OUT_STRIDE]>(&sKV[0][0][0]);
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

template<int D, int H, int Chunk, class Batch = Requests, int Packed = 0, typename T = half>
__global__ __launch_bounds__(128)
void AttentionTC(Batch batch, Geometry g, const T * __restrict__ query,
        const int32_t * __restrict__ indices, float * __restrict__ partialO,
        float2 * __restrict__ partialML, int firstRow) {
    AttentionPartialsTC<D, H, Chunk, Batch, Packed, T>(batch, g, query, indices, partialO, partialML, firstRow);
}

// One head group per grid slice. The final split folds the same four
// accumulators as MergeGateVec4Kernel. Empty chunks participate in arrival.
template<class Batch, int FixedSplits = 0>
__global__ __launch_bounds__(128)
void AttentionMergeGate8(Batch batch, Geometry g, const half *query, const int32_t *indices,
        float *partialO, float2 *partialML, int firstRow, const half *gate, half *output, int *arrivals) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    AttentionPartialsTC<256, 8, 128, Batch, 0, half>(batch, g, query, indices, partialO, partialML, firstRow);
    __syncthreads();
    __shared__ int last;
    const int splits = FixedSplits ? FixedSplits : int(gridDim.x);
    const int tid = threadIdx.x, lane = tid & 31;
    if (!tid) {
        const int index = blockIdx.y * gridDim.z + blockIdx.z;
        unsigned ticket;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                     : "=r"(ticket) : "l"(arrivals + index) : "memory");
        last = ticket + 1 == splits;
        if (last) atomicExch(arrivals + index, 0);
    }
    __syncthreads();
    if (!last) return;
    const int row = firstRow + blockIdx.y;
#pragma unroll 1
    for (int h = tid >> 5; h < 8; h += 4) {
        const int head = blockIdx.z * 8 + h;
        const uint64_t slot = uint64_t(row) * g.heads + head;
        const float2 ml = lane < splits ? partialML[slot * splits + lane] : make_float2(-FLT_MAX, 0.f);
        const float mx = Max(ml.x);
        const float weight = ml.x > -FLT_MAX * 0.5f ? __expf(ml.x - mx) : 0.f;
        const float den = Sum(ml.y * weight);
        const float inv = den > 0.f ? 1.f / den : 0.f;
        const auto *values = reinterpret_cast<const float4 *>(partialO + slot * splits * 256);
#pragma unroll
        for (int d4 = lane; d4 < 64; d4 += 32) {
            // Interleave the four independent sums. Issue the loads together
            // instead of waiting for each split before reading the next one.
            float4 acc[4] = {};
#pragma unroll
            for (int base = 0; base < splits; base += 4) {
#pragma unroll
                for (int group = 0; group < 4; ++group) {
                    const int c = base + group;
                    if (c >= splits) continue;
                    const float w = __shfl_sync(0xffffffff, weight, c);
                    if (w == 0.f) continue; // empty chunks do not write partialO
                    const float4 v = values[c * 64 + d4];
                    acc[group].x = fmaf(v.x, w, acc[group].x);
                    acc[group].y = fmaf(v.y, w, acc[group].y);
                    acc[group].z = fmaf(v.z, w, acc[group].z);
                    acc[group].w = fmaf(v.w, w, acc[group].w);
                }
            }
            float4 total = {};
#pragma unroll
            for (int group = 0; group < 4; ++group) {
                total.x += acc[group].x; total.y += acc[group].y;
                total.z += acc[group].z; total.w += acc[group].w;
            }
            const half *src = gate + slot * 512 + 256 + d4 * 4;
            half *dst = output + slot * 256 + d4 * 4;
            dst[0] = Qwen4AttentionGate(QsaElem<half>::FromFloat(total.x * inv), src[0]);
            dst[1] = Qwen4AttentionGate(QsaElem<half>::FromFloat(total.y * inv), src[1]);
            dst[2] = Qwen4AttentionGate(QsaElem<half>::FromFloat(total.z * inv), src[2]);
            dst[3] = Qwen4AttentionGate(QsaElem<half>::FromFloat(total.w * inv), src[3]);
        }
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
