// Each possible predecessor scores the next position independently. Keep the
// rank-order FP32 additions of the host selector, including its initial logit.
namespace {
__global__ void DFlashTransitionScores(const float2 *candidates, const float *hidden,
        const uint16_t *predecessor, const uint16_t *successor,
        const FastllmDFlashSelection *request, float *scores, int topK, int rank) {
    int slots = gridDim.y;
    candidates += size_t(blockIdx.z) * slots * topK;
    hidden += size_t(blockIdx.z) * slots * rank;
    scores += size_t(blockIdx.z) * slots * topK * topK;
    request += blockIdx.z;
    const int prev = blockIdx.x, pos = blockIdx.y, tid = threadIdx.x;
    if (pos == 0 && prev != 0) return;
    int previous = pos ? int(candidates[(pos - 1) * topK + prev].x) : request->anchor;
    if (unsigned(previous) >= unsigned(request->vocab)) previous = 0;
    __shared__ float context[256];
    extern __shared__ float products[];
    for (int r = tid; r < rank; r += blockDim.x) {
        float value = __uint_as_float(unsigned(predecessor[size_t(previous) * rank + r]) << 16);
        context[r] = __fmul_rn(value, hidden[pos * rank + r]);
    }
    __syncthreads();
    for (int i = tid; i < topK * rank; i += blockDim.x) {
        const int c = i / rank, r = i % rank;
        int token = int(candidates[pos * topK + c].x);
        if (unsigned(token) >= unsigned(request->vocab)) token = 0;
        const float value = __uint_as_float(unsigned(successor[size_t(token) * rank + r]) << 16);
        products[c * (rank + 1) + r] = __fmul_rn(context[r], value);
    }
    __syncthreads();
    if (tid < topK) {
        float sum = candidates[pos * topK + tid].y;
        for (int r = 0; r < rank; ++r)
            sum = __fadd_rn(sum, products[tid * (rank + 1) + r]);
        scores[(pos * topK + prev) * topK + tid] = sum;
    }
}

__global__ void DFlashSelectPath(const float2 * __restrict__ candidates, const float * __restrict__ scores,
        const FastllmDFlashSelection * __restrict__ request, int slots, int topK) {
    candidates += size_t(blockIdx.x) * slots * topK;
    scores += size_t(blockIdx.x) * slots * topK * topK;
    request += blockIdx.x;
    const int lane = threadIdx.x;
    const float temp = request->temperature;
    const bool greedy = (temp == 0.f);
    const bool unitTemp = (temp == 1.f);
    const int vocab = request->vocab;
    int *candIds = request->candidateIds;
    float *probs = request->probabilities;
    int *toks = request->tokens;
    float *verIds = request->verifyIds;
    __shared__ float sProb[32];
    const bool useBellman = greedy && ((request->flags & 1) != 0) && slots > 1 && slots <= 16 && topK <= 32;
    const bool alignTopP = !greedy && ((request->flags & 2) != 0);

    __shared__ float sVNext[32];
    __shared__ float sVCur[32];
    __shared__ int8_t sBestC[16][32];
    __shared__ bool sValidDp[16][32];

    if (useBellman) {
        if (lane < 32) sVNext[lane] = 0.f;
        __syncwarp();
        for (int pos = slots - 1; pos >= 0; --pos) {
            const int prevLimit = (pos == 0) ? 1 : topK;
            for (int p = 0; p < prevLimit; ++p) {
                const float s = lane < topK ? scores[(pos * topK + p) * topK + lane] : -CUDART_INF_F;
                float best = s;
                for (int offset = 16; offset; offset /= 2)
                    best = fmaxf(best, __shfl_xor_sync(0xffffffff, best, offset));
                const bool ok = isfinite(best);
                // Calibrate greedy-argmax match probability with tau=0.5 so Bellman DP never sacrifices
                // a clear pos-0 argmax on flat prose while still breaking near-ties on structured code/math.
                float pr = (lane < topK && ok) ? expf(__fmul_rn(s - best, 2.0f)) : 0.f;
                float sum = 0.f;
                for (int c = 0; c < topK; ++c) sum = __fadd_rn(sum, __shfl_sync(0xffffffff, pr, c));
                const bool valid = ok && isfinite(sum) && sum > 0.f;
                pr = valid ? __fmul_rn(pr, __fdiv_rn(1.f, sum)) : 0.f;
                const float nextV = (lane < topK && pos + 1 < slots) ? sVNext[lane] : 0.f;
                const float val = (lane < topK && valid) ? __fmul_rn(pr, 1.f + nextV) : -1.f;
                float bestVal = val;
                for (int offset = 16; offset; offset /= 2)
                    bestVal = fmaxf(bestVal, __shfl_xor_sync(0xffffffff, bestVal, offset));
                int bestC = __ffs(__ballot_sync(0xffffffff, lane < topK && val == bestVal)) - 1;
                if (bestC < 0 || !valid) bestC = 0;
                if (lane == 0) {
                    sBestC[pos][p] = int8_t(bestC);
                    sValidDp[pos][p] = valid;
                    sVCur[p] = valid ? bestVal : 0.f;
                }
            }
            __syncwarp();
            if (lane < prevLimit) sVNext[lane] = sVCur[lane];
            __syncwarp();
        }
    }

    int prev = 0;
    if (lane == 0 && verIds) verIds[0] = float(request->anchor);
    for (int pos = 0; pos < slots; ++pos) {
        const int i = pos * topK + lane;
        const int id = lane < topK ? int(__ldg(&candidates[i].x)) : 0;
        float prob;
        bool validScore;
        if (useBellman) {
            const int chosen = int(sBestC[pos][prev]);
            validScore = sValidDp[pos][prev];
            prev = chosen;
            prob = (lane == prev) ? 1.f : 0.f;
        } else {
            float s = lane < topK ? scores[(pos * topK + prev) * topK + lane] : -CUDART_INF_F;
            if (!greedy) s = __fdiv_rn(s, request->temperature);
            float best = s;
            for (int offset = 16; offset; offset /= 2)
                best = fmaxf(best, __shfl_xor_sync(0xffffffff, best, offset));
            if (greedy) {
                // The host selector breaks equal scores in candidate order.
                prev = __ffs(__ballot_sync(0xffffffff, lane < topK && s == best)) - 1;
                validScore = prev >= 0 && isfinite(best);
                if (!validScore) prev = 0;
                prob = lane == prev ? 1.f : 0.f;
            } else {
                prob = (lane < topK && isfinite(best)) ? expf(s - best) : 0.f;
                float sum = 0.f;
                for (int c = 0; c < topK; ++c) sum = __fadd_rn(sum, __shfl_sync(0xffffffff, prob, c));
                validScore = isfinite(sum) && sum > 0.f;
                prob = validScore ? __fmul_rn(prob, __fdiv_rn(1.f, sum)) : 0.f;
                if (alignTopP && validScore) {
                    const int effK = (request->topK > 0 && request->topK < topK) ? request->topK : topK;
                    const float effP = (request->topP > 0.f && request->topP < 1.f) ? request->topP : 1.f;
                    if (effK < topK || effP < 1.f) {
                        int rk = 0;
                        for (int c = 0; c < topK; ++c) {
                            const float sc = __shfl_sync(0xffffffff, s, c);
                            if (sc > s || (sc == s && c < lane)) ++rk;
                        }
                        if (lane >= topK || rk >= effK) prob = 0.f;
                        float kSum = 0.f;
                        for (int c = 0; c < topK; ++c) kSum = __fadd_rn(kSum, __shfl_sync(0xffffffff, prob, c));
                        if (isfinite(kSum) && kSum > 0.f) {
                            prob = __fmul_rn(prob, __fdiv_rn(1.f, kSum));
                        }
                        if (effP < 1.f) {
                            float mass = 0.f;
                            int keepRank = effK - 1;
                            float boundaryP = 0.f;
                            for (int r = 0; r < effK; ++r) {
                                const unsigned mask = __ballot_sync(0xffffffff, lane < topK && rk == r);
                                const int who = __ffs(mask) - 1;
                                const float pr = (who >= 0) ? __shfl_sync(0xffffffff, prob, who) : 0.f;
                                mass = __fadd_rn(mass, pr);
                                if (mass >= effP) {
                                    keepRank = r;
                                    boundaryP = pr;
                                    break;
                                }
                            }
                            if (lane < topK && rk > keepRank && prob < boundaryP) prob = 0.f;
                            float pSum = 0.f;
                            for (int c = 0; c < topK; ++c) pSum = __fadd_rn(pSum, __shfl_sync(0xffffffff, prob, c));
                            if (isfinite(pSum) && pSum > 0.f) {
                                prob = __fmul_rn(prob, __fdiv_rn(1.f, pSum));
                            }
                        }
                    }
                }
                float cumulative = 0.f;
                prev = -1;
                for (int c = 0; c < topK; ++c) {
                    const float pc = __shfl_sync(0xffffffff, prob, c);
                    cumulative = __fadd_rn(cumulative, pc);
                    if (pc > 0.f && request->uniforms[pos] < cumulative) { prev = c; break; }
                }
                if (prev < 0) {
                    prev = topK - 1;
                    for (int c = topK - 1; c >= 0; --c) {
                        if (__shfl_sync(0xffffffff, prob, c) > 0.f) { prev = c; break; }
                    }
                }
            }
            prev = __shfl_sync(0xffffffffu, prev, 0);
        }
        // Never use a malformed top-k ID as an embedding or codebook address.
        // The verifier reports this request error with its existing acceptance readback.
        const bool invalid = __any_sync(0xffffffffu, unsigned(id) >= unsigned(vocab)) ||
                             !validScore;
        if (lane < topK) {
            candIds[i] = invalid ? -1 : id;
            probs[i] = prob;
        }
        const int chosenId = __shfl_sync(0xffffffffu, id, prev);
        if (lane == 0) {
            const int token = invalid ? 0 : chosenId;
            toks[pos] = token;
            if (verIds) verIds[pos + 1] = float(token);
        }
    }
}

// Single-wave 56-CTA (2 prevs/CTA) bit-exact DFlashTransitionScores for topK=16, rank=256.
// Halves successor codebook loads via uint4 coalesced SMEM caching and eliminates the 16 KB products buffer.
__global__ __launch_bounds__(256, 4)
void DFlashTransitionScoresFast2(
        const float2 * __restrict__ candidates,
        const float * __restrict__ hidden,
        const uint16_t * __restrict__ predecessor,
        const uint16_t * __restrict__ successor,
        const FastllmDFlashSelection * __restrict__ request,
        float * __restrict__ scores) {
    constexpr int kTopK = 16;
    constexpr int kRank = 256;
    constexpr int kPrevPerCta = 2;
    const int slots = gridDim.y;
    candidates += size_t(blockIdx.z) * slots * kTopK;
    hidden += size_t(blockIdx.z) * slots * kRank;
    scores += size_t(blockIdx.z) * slots * kTopK * kTopK;
    request += blockIdx.z;

    const int pos = blockIdx.y;
    const int prevBase = blockIdx.x * kPrevPerCta;
    const int tid = threadIdx.x;
    if (pos == 0 && prevBase != 0) return;
    const int nPrev = (pos == 0) ? 1 : kPrevPerCta;
    const int vocab = request->vocab;

    __shared__ float sCtx[kPrevPerCta][kRank];
    __shared__ uint16_t sSucc[kTopK][kRank];
    __shared__ float2 sCand[kTopK];
    if (tid < kTopK) sCand[tid] = __ldg(&candidates[pos * kTopK + tid]);
    __syncthreads();

    const uint4 * __restrict__ predU4 = reinterpret_cast<const uint4 *>(predecessor);
    const uint4 * __restrict__ succU4 = reinterpret_cast<const uint4 *>(successor);
    for (int p = 0; p < nPrev; ++p) {
        int previous = pos ? int(__ldg(&candidates[(pos - 1) * kTopK + prevBase + p].x)) : request->anchor;
        if (unsigned(previous) >= unsigned(vocab)) previous = 0;
        if (tid < 32) {
            const uint4 pv = __ldg(predU4 + size_t(previous) * 32 + tid);
            const float4 h0 = __ldg(reinterpret_cast<const float4 *>(hidden + pos * kRank + tid * 8));
            const float4 h1 = __ldg(reinterpret_cast<const float4 *>(hidden + pos * kRank + tid * 8 + 4));
            const int b = tid * 8;
            sCtx[p][b + 0] = __fmul_rn(__uint_as_float(pv.x << 16), h0.x);
            sCtx[p][b + 1] = __fmul_rn(__uint_as_float(pv.x & 0xffff0000u), h0.y);
            sCtx[p][b + 2] = __fmul_rn(__uint_as_float(pv.y << 16), h0.z);
            sCtx[p][b + 3] = __fmul_rn(__uint_as_float(pv.y & 0xffff0000u), h0.w);
            sCtx[p][b + 4] = __fmul_rn(__uint_as_float(pv.z << 16), h1.x);
            sCtx[p][b + 5] = __fmul_rn(__uint_as_float(pv.z & 0xffff0000u), h1.y);
            sCtx[p][b + 6] = __fmul_rn(__uint_as_float(pv.w << 16), h1.z);
            sCtx[p][b + 7] = __fmul_rn(__uint_as_float(pv.w & 0xffff0000u), h1.w);
        }
    }
    for (int idx = tid; idx < kTopK * 32; idx += 256) {
        const int c = idx >> 5;
        const int u = idx & 31;
        int tok = int(sCand[c].x);
        if (unsigned(tok) >= unsigned(vocab)) tok = 0;
        reinterpret_cast<uint4 *>(sSucc[c])[u] = __ldg(succU4 + size_t(tok) * 32 + u);
    }
    __syncthreads();

    if (tid < nPrev * kTopK) {
        const int p = tid >> 4;
        const int c = tid & 15;
        float sum = sCand[c].y;
        const float * __restrict__ ctx = sCtx[p];
        const uint32_t * __restrict__ su = reinterpret_cast<const uint32_t *>(sSucc[c]);
#pragma unroll 8
        for (int r2 = 0; r2 < 128; ++r2) {
            const uint32_t pair = su[r2];
            sum = __fadd_rn(sum, __fmul_rn(ctx[r2 * 2 + 0], __uint_as_float(pair << 16)));
            sum = __fadd_rn(sum, __fmul_rn(ctx[r2 * 2 + 1], __uint_as_float(pair & 0xffff0000u)));
        }
        scores[(pos * kTopK + prevBase + p) * kTopK + c] = sum;
    }
}
} // namespace

void FastllmCudaDFlashSelect(const float *candidates, const float *hidden,
        const void *predecessor, const void *successor, const FastllmDFlashSelection *request,
        float *scores, int slots, int topK, int rank, int batch) {
    if (slots <= 0 || slots > 16 || topK <= 0 || topK > 32 || rank <= 0 || rank > 256)
        throw std::invalid_argument("Unsupported DFlash selector dimensions");
    auto pairs = reinterpret_cast<const float2 *>(candidates);
    if (topK == 16 && rank == 256 &&
        ((reinterpret_cast<uintptr_t>(predecessor) | reinterpret_cast<uintptr_t>(successor) |
          reinterpret_cast<uintptr_t>(hidden)) & 15) == 0) {
        DFlashTransitionScoresFast2<<<dim3(8, slots, batch), 256, 0, cudaStreamPerThread>>>(
            pairs, hidden, static_cast<const uint16_t *>(predecessor),
            static_cast<const uint16_t *>(successor), request, scores);
    } else {
        DFlashTransitionScores<<<dim3(topK, slots, batch), 256, topK * (rank + 1) * sizeof(float), cudaStreamPerThread>>>(
            pairs, hidden, static_cast<const uint16_t *>(predecessor), static_cast<const uint16_t *>(successor),
            request, scores, topK, rank);
    }
    DFlashSelectPath<<<batch, 32, 0, cudaStreamPerThread>>>(pairs, scores, request, slots, topK);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DFlash selector launch failed");
}
