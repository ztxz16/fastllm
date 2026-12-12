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

__global__ void DFlashSelectPath(const float2 *candidates, const float *scores,
        const FastllmDFlashSelection *request, int slots, int topK) {
    candidates += size_t(blockIdx.x) * slots * topK;
    scores += size_t(blockIdx.x) * slots * topK * topK;
    request += blockIdx.x;
    const int lane = threadIdx.x;
    const bool greedy = request->temperature == 0.f;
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
    if (lane == 0 && request->verifyIds) request->verifyIds[0] = float(request->anchor);
    for (int pos = 0; pos < slots; ++pos) {
        const int i = pos * topK + lane;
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
        }
        // Never use a malformed top-k ID as an embedding or codebook address.
        // The verifier reports this request error with its existing acceptance readback.
        const int id = lane < topK ? int(candidates[i].x) : 0;
        const bool invalid = __any_sync(0xffffffff, unsigned(id) >= unsigned(request->vocab)) ||
                             !validScore;
        if (lane < topK) {
            request->candidateIds[i] = invalid ? -1 : id;
            request->probabilities[i] = prob;
        }
        if (lane == 0) {
            const int token = invalid ? 0 : int(candidates[pos * topK + prev].x);
            request->tokens[pos] = token;
            if (request->verifyIds) request->verifyIds[pos + 1] = float(token);
        }
    }
}
} // namespace

void FastllmCudaDFlashSelect(const float *candidates, const float *hidden,
        const void *predecessor, const void *successor, const FastllmDFlashSelection *request,
        float *scores, int slots, int topK, int rank, int batch) {
    if (slots <= 0 || slots > 16 || topK <= 0 || topK > 32 || rank <= 0 || rank > 256)
        throw std::invalid_argument("Unsupported DFlash selector dimensions");
    auto pairs = reinterpret_cast<const float2 *>(candidates);
    DFlashTransitionScores<<<dim3(topK, slots, batch), 256, topK * (rank + 1) * sizeof(float), cudaStreamPerThread>>>(
        pairs, hidden, static_cast<const uint16_t *>(predecessor), static_cast<const uint16_t *>(successor),
        request, scores, topK, rank);
    DFlashSelectPath<<<batch, 32, 0, cudaStreamPerThread>>>(pairs, scores, request, slots, topK);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DFlash selector launch failed");
}
