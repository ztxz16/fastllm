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
    int prev = 0;
    if (lane == 0 && request->verifyIds) request->verifyIds[0] = float(request->anchor);
    for (int pos = 0; pos < slots; ++pos) {
        const int i = pos * topK + lane;
        float s = lane < topK ? scores[(pos * topK + prev) * topK + lane] : -CUDART_INF_F;
        if (!greedy) s = __fdiv_rn(s, request->temperature);
        float best = s;
        for (int offset = 16; offset; offset /= 2)
            best = fmaxf(best, __shfl_xor_sync(0xffffffff, best, offset));
        float prob;
        bool validScore;
        if (greedy) {
            // The host selector breaks equal scores in candidate order.
            prev = __ffs(__ballot_sync(0xffffffff, lane < topK && s == best)) - 1;
            validScore = prev >= 0 && isfinite(best);
            if (!validScore) prev = 0;
            prob = lane == prev ? 1.f : 0.f;
        } else {
            prob = expf(s - best);
            float sum = 0;
            for (int c = 0; c < topK; ++c) sum = __fadd_rn(sum, __shfl_sync(0xffffffff, prob, c));
            validScore = isfinite(sum) && sum > 0.f;
            prob = __fmul_rn(prob, __fdiv_rn(1.f, sum));
            float cumulative = 0;
            prev = topK - 1;
            for (int c = 0; c < topK; ++c) {
                cumulative = __fadd_rn(cumulative, __shfl_sync(0xffffffff, prob, c));
                if (request->uniforms[pos] < cumulative) { prev = c; break; }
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
