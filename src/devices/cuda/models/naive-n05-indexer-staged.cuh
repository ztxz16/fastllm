#pragma once
namespace naive_indexer_batch {

// FP8 Indexer payloads, either standalone or at the tail of a BF16 KV row.
// Copy the key scale in the same async group as K, using the physical byte pitch.
template<int Threads = 128>
__device__ __forceinline__ void LoadStagedKey(const Row &r,int first,int n,int t,
                                             unsigned char *destination) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using namespace naive_dsa_mma;
    constexpr int Pitch=kIndexerDim+16;
    const size_t rowBytes=(size_t)r.stride*(r.key.fp8?1:2);
    const bool onePage=!r.key.pages || r.key.pageLen%kKeys==0;
    const auto tile=onePage?r.key.IndexRow(first,r.stride):FastllmNaiveKVRow{};
    for(int i=t;i<kKeys*8;i+=Threads) {
        const int key=i/8,d=i%8*16;
        const auto base=onePage?FastllmNaiveKVRow((const char*)tile.data+(size_t)key*rowBytes,true)
            :r.key.IndexRow(min(first+key,n-1),r.stride);
        LoadScoreVector<false>(destination+key*Pitch+d,(const unsigned char*)base.data+d,first+key<n);
    }
    if(t<kKeys && r.key.scaledIndexer) {
        const auto base=onePage?FastllmNaiveKVRow((const char*)tile.data+(size_t)t*rowBytes,true)
            :r.key.IndexRow(min(first+t,n-1),r.stride);
        LoadScoreVector<false>(destination+t*Pitch+128,(const unsigned char*)base.data+128,first+t<n);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ int SharedHeadOffset(int row, int head) { return row * 17 + head; }

// Register-only 4-lane warp-shuffle reduction preserving the exact ordered
// sixteen-head FP32 FMA sequence with zero shared-memory transpose or barriers.
__device__ __forceinline__ void ReduceHeadScoresExact(
        const float (&dLo)[4], const float (&dHi)[4],
        const float *qScales, const float *qWeights,
        int sub, int baseLane, float ks0, float ks1,
        int key0, int key1, int first, int end, int begin, unsigned *outScores) {
    const float sLo0 = qScales[sub * 2 + 0], sLo1 = qScales[sub * 2 + 1];
    const float sHi0 = qScales[8 + sub * 2 + 0], sHi1 = qScales[8 + sub * 2 + 1];
    const float v0Lo0 = fmaxf(dLo[0] * sLo0, 0.f);
    const float v0Lo1 = fmaxf(dLo[1] * sLo1, 0.f);
    const float v1Lo0 = fmaxf(dLo[2] * sLo0, 0.f);
    const float v1Lo1 = fmaxf(dLo[3] * sLo1, 0.f);
    const float v0Hi0 = fmaxf(dHi[0] * sHi0, 0.f);
    const float v0Hi1 = fmaxf(dHi[1] * sHi1, 0.f);
    const float v1Hi0 = fmaxf(dHi[2] * sHi0, 0.f);
    const float v1Hi1 = fmaxf(dHi[3] * sHi1, 0.f);
    float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
    for (int src = 0; src < 4; ++src) {
        const float a0 = __shfl_sync(0xffffffffu, v0Lo0, baseLane + src);
        const float a1 = __shfl_sync(0xffffffffu, v0Lo1, baseLane + src);
        const float b0 = __shfl_sync(0xffffffffu, v1Lo0, baseLane + src);
        const float b1 = __shfl_sync(0xffffffffu, v1Lo1, baseLane + src);
        if (sub == 0) {
            sum0 = fmaf(a0, qWeights[src * 2 + 0], sum0);
            sum0 = fmaf(a1, qWeights[src * 2 + 1], sum0);
        } else if (sub == 1) {
            sum1 = fmaf(b0, qWeights[src * 2 + 0], sum1);
            sum1 = fmaf(b1, qWeights[src * 2 + 1], sum1);
        }
    }
#pragma unroll
    for (int src = 0; src < 4; ++src) {
        const float a0 = __shfl_sync(0xffffffffu, v0Hi0, baseLane + src);
        const float a1 = __shfl_sync(0xffffffffu, v0Hi1, baseLane + src);
        const float b0 = __shfl_sync(0xffffffffu, v1Hi0, baseLane + src);
        const float b1 = __shfl_sync(0xffffffffu, v1Hi1, baseLane + src);
        if (sub == 0) {
            sum0 = fmaf(a0, qWeights[8 + src * 2 + 0], sum0);
            sum0 = fmaf(a1, qWeights[8 + src * 2 + 1], sum0);
        } else if (sub == 1) {
            sum1 = fmaf(b0, qWeights[8 + src * 2 + 0], sum1);
            sum1 = fmaf(b1, qWeights[8 + src * 2 + 1], sum1);
        }
    }
    if (sub == 0 && first + key0 < end)
        outScores[first + key0 - begin] = naive_topk::OrderedScoreBits(sum0 * ks0);
    else if (sub == 1 && first + key1 < end)
        outScores[first + key1 - begin] = naive_topk::OrderedScoreBits(sum1 * ks1);
}

template<int Queries = 1, class ScoreBatch = Batch, bool PackedQueries = false>
__global__ __launch_bounds__(Queries == 8 ? 256 : 128, Queries == 8 ? 2 : Queries == 4 ? 6 : Queries == 2 ? 8 : 10)
void HopperScoresSharedHead(const BF16 *weights,ScoreBatch batch) {
    static_assert(Queries == 1 || Queries == 2 || Queries == 4 || Queries == 8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && CUDART_VERSION >= 12040
    using namespace naive_dsa_mma;
    constexpr int Threads = (Queries == 8) ? 256 : 128;
    constexpr int QPerGroup = (Queries == 8) ? 4 : Queries;
    const int baseRow = blockIdx.y * Queries;
    Row r = batch.rows[baseRow]; r.key.Bind(r.cache);
    const int begin = r.Begin(), tileStride = int(gridDim.x) * kKeys;
    const int t = threadIdx.x;
    const int wg = (Queries == 8) ? (t >> 7) : 0;
    __shared__ int sEnds[Queries];
    __shared__ int sMaxEnd;
    if (t < Queries) sEnds[t] = begin + batch.rows[baseRow + t].Count();
    __syncthreads();
    if (t == 0) {
        int m = begin;
#pragma unroll
        for (int q = 0; q < Queries; ++q) m = max(m, sEnds[q]);
        sMaxEnd = m;
    }
    __syncthreads();
    const int n = sMaxEnd;
    int first = begin + int(blockIdx.x) * kKeys;
    if (first >= n) return;
    int myEnds[QPerGroup];
    unsigned *myScores[QPerGroup];
#pragma unroll
    for (int ql = 0; ql < QPerGroup; ++ql) {
        const int q = wg * QPerGroup + ql;
        myEnds[ql] = sEnds[q];
        myScores[ql] = batch.rows[baseRow + q].scores;
    }
    constexpr int Padding = 16, Step = 32;
    __shared__ __align__(16) unsigned char qs[Queries][kHeads][kIndexerDim + Padding];
    __shared__ __align__(16) unsigned char buffers[2][kKeys][kIndexerDim + Padding];
    __shared__ float scales[Queries][kHeads], weightsF[Queries][kHeads];
    const int localT = t & 127;
    const int lane = localT & 31, warp = localT >> 5;
    const int sub = lane & 3, baseLane = lane & ~3;
    const int key0 = warp * 16 + (lane >> 2), key1 = key0 + 8;
#pragma unroll
    for (int q = 0; q < Queries; ++q) {
        const auto &row = batch.rows[baseRow + q];
        const bool live = sEnds[q] > begin;
        if constexpr (PackedQueries) {
            for (int i = t; i < kHeads * kIndexerDim / 16; i += Threads) {
                const auto *src = reinterpret_cast<const uint8_t *>(row.query) + i * 16;
                LoadScoreVector<false>(&qs[q][i / (kIndexerDim / 16)][i % (kIndexerDim / 16) * 16], src, live);
            }
        } else {
            for (int i = t; i < kHeads * kIndexerDim; i += Threads)
                qs[q][i / kIndexerDim][i % kIndexerDim] = live
                    ? __nv_cvt_float_to_fp8((float)row.query[i], __NV_SATFINITE, __NV_E4M3) : 0;
        }
        if (t < kHeads) { scales[q][t] = live ? row.scale[t] : 0.f; weightsF[q][t] = (float)weights[row.sequence * kHeads + t]; }
    }
    LoadStagedKey<Threads>(r, first, n, t, &buffers[0][0][0]);
    int stage = 0;
    for (; first < n; first += tileStride, stage ^= 1) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (first + tileStride < n) LoadStagedKey<Threads>(r, first + tileStride, n, t, &buffers[stage ^ 1][0][0]);
        auto &ks = buffers[stage];
        float dots[QPerGroup][2][4] = {};
#pragma unroll
        for (int d = 0; d < kIndexerDim; d += Step) {
            uint32_t a[4];
            Load4(a, &ks[warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][d + (lane >> 4) * (Step / 2)]);
#pragma unroll
            for (int ql = 0; ql < QPerGroup; ++ql) {
                const int q = wg * QPerGroup + ql;
#pragma unroll
                for (int group = 0; group < 2; ++group) {
                    uint32_t b[2];
                    Load2(b, &qs[q][group * 8 + (lane & 7)][d + ((lane >> 3) & 1) * (Step / 2)]);
                    MmaFp8(dots[ql][group], a, b);
                }
            }
        }
        const float ks0 = r.key.scaledIndexer ? *(const float *)&ks[key0][128] : 1.f;
        const float ks1 = r.key.scaledIndexer ? *(const float *)&ks[key1][128] : 1.f;
#pragma unroll
        for (int ql = 0; ql < QPerGroup; ++ql) {
            const int q = wg * QPerGroup + ql;
            ReduceHeadScoresExact(dots[ql][0], dots[ql][1], scales[q], weightsF[q], sub, baseLane, ks0, ks1,
                key0, key1, first, myEnds[ql], begin, myScores[ql]);
        }
    }
#endif
}

}
