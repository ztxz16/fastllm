#ifndef CUDA_API_PER_THREAD_DEFAULT_STREAM
#define CUDA_API_PER_THREAD_DEFAULT_STREAM
#endif
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include "devices/cuda/fastllm-cuda-mtp.cuh"
#include "devices/cuda/fastllm-cuda-sampling.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <tuple>
#include <type_traits>
#include <climits>
#include <memory>
#include <random>
#include <vector>

namespace {
constexpr int Threads = 256, Tile = 1024;
struct Partial { float max, sum, best; int token; };
struct Workspace {
    unsigned long long verifyRound = 0;
    int device = 0;
    Partial *partials = nullptr;
    int *results = nullptr, *hostResults = nullptr;
    cudaEvent_t resultReady = nullptr;
    float *temperatures = nullptr;
    unsigned long long *counter = nullptr;
    void *descriptors = nullptr;
    size_t descriptorCapacity = 0;
    size_t partialCapacity = 0, resultCapacity = 0, temperatureCapacity = 0;
    std::vector<float> savedTemperatures;
    unsigned long long seed = std::mt19937_64(std::random_device{}())();
    Workspace() { cudaGetDevice(&device); }
    ~Workspace() {
        int previous = device;
        cudaGetDevice(&previous); cudaSetDevice(device);
        if (resultReady) cudaEventDestroy(resultReady);
        cudaFree(partials); cudaFree(results); cudaFreeHost(hostResults);
        cudaFree(temperatures); cudaFree(counter); cudaFree(descriptors);
        cudaSetDevice(previous);
    }
    bool Prepare(size_t partialCount, size_t resultCount) {
        if (resultCount && !resultReady &&
            cudaEventCreateWithFlags(&resultReady, cudaEventDisableTiming) != cudaSuccess) return false;
        if (!counter) {
            if (cudaMalloc(&counter, sizeof(*counter)) != cudaSuccess ||
                cudaMemsetAsync(counter, 0, sizeof(*counter), cudaStreamPerThread) != cudaSuccess)
                return false;
        }
        if (partialCount > partialCapacity) {
            cudaFree(partials); partials = nullptr; partialCapacity = 0;
            if (cudaMalloc(&partials, partialCount * sizeof(Partial)) != cudaSuccess) return false;
            partialCapacity = partialCount;
        }
        if (resultCount > resultCapacity) {
            cudaFree(results); if (hostResults) cudaFreeHost(hostResults);
            results = nullptr; hostResults = nullptr; resultCapacity = 0;
            if (cudaMalloc(&results, resultCount * sizeof(int)) != cudaSuccess ||
                cudaMallocHost(&hostResults, resultCount * sizeof(int)) != cudaSuccess) return false;
            resultCapacity = resultCount;
        }
        return true;
    }
    bool SetTemperatures(const float *t, int batch, bool &uniform) {
        uniform = true;
        for (int b = 0; b < batch; ++b) {
            if (!std::isfinite(t[b]) || t[b] <= 0) return false;
            uniform &= t[b] == t[0];
        }
        if (uniform) return true;
        if ((size_t)batch > temperatureCapacity) {
            cudaFree(temperatures); temperatures = nullptr; temperatureCapacity = 0;
            if (cudaMalloc(&temperatures, batch * sizeof(float)) != cudaSuccess) return false;
            temperatureCapacity = batch; savedTemperatures.clear();
        }
        if (savedTemperatures.size() != (size_t)batch ||
            !std::equal(savedTemperatures.begin(), savedTemperatures.end(), t)) {
            savedTemperatures.assign(t, t + batch);
            // This only uploads on a changed, nonuniform batch. Complete the
            // staging before the next call can resize/reuse the host vector.
            if (cudaMemcpy(temperatures, savedTemperatures.data(), batch * sizeof(float),
                    cudaMemcpyHostToDevice) != cudaSuccess) return false;
        }
        return true;
    }
    bool SetDescriptors(const void *host, size_t bytes) {
        if (bytes > descriptorCapacity) {
            cudaFree(descriptors); descriptors = nullptr; descriptorCapacity = 0;
            if (cudaMalloc(&descriptors, bytes) != cudaSuccess) return false;
            descriptorCapacity = bytes;
        }
        // Complete staging before the caller reuses its host descriptor array.
        return cudaMemcpy(descriptors, host, bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    }
};
Workspace &GetWorkspace() {
    int device = 0; cudaGetDevice(&device);
    static thread_local std::map<int, std::unique_ptr<Workspace>> workspaces;
    auto &ws = workspaces[device];
    if (!ws) ws.reset(new Workspace);
    return *ws;
}
__device__ float Uniform(unsigned int x) {
    // Put the well-resolved Gumbel tail at u -> 0; avoid either endpoint.
    return fminf(fmaxf((float)x * 0x1p-32f, 0x1p-32f), 0x1.fffffep-1f);
}
__device__ float Gumbel(unsigned int x) { return -logf(-log1pf(-Uniform(x))); }
__device__ void InitSmallAcceptanceRng(curandStatePhilox4_32_10_t &rng, unsigned long long seed,
                                       int row, int drafts, unsigned long long round) {
    // Keep acceptance uniforms disjoint from both draft and residual Gumbels.
    const uint64_t stride = (uint64_t(drafts) + 15) / 16 * 16;
    curand_init(seed ^ 0xd2b74407b1ce6e93ULL, row, round * stride, &rng);
}
__device__ bool Better(float x, int id, float y, int other) {
    return x > y || (x == y && id < other);
}
__device__ Partial Reduce(Partial v, Partial *shared) {
    int tid = threadIdx.x;
    shared[tid] = v; __syncthreads();
    for (int stride = Threads / 2; stride; stride >>= 1) {
        if (tid < stride) {
            Partial a = shared[tid], b = shared[tid + stride];
            float m = fmaxf(a.max, b.max);
            a.sum = isfinite(m) ? a.sum * expf(a.max - m) + b.sum * expf(b.max - m) : 0;
            a.max = m;
            if (Better(b.best, b.token, a.best, a.token)) { a.best = b.best; a.token = b.token; }
            shared[tid] = a;
        }
        __syncthreads();
    }
    return shared[0];
}
template<int Peers> struct DraftFeedback {
    static constexpr int count = Peers;
    float *tokens[Peers];
    float *positions[Peers];
    int *lengths[Peers];
    int position;
    int length;
};
struct DraftSubsetRow {
    const float *logits;
    const int *rows;
    __device__ __forceinline__ float operator[](size_t id) const {
        const int row = rows[id];
        return row >= 0 ? logits[row] : -INFINITY;
    }
};
template<int Peers> struct DraftShardRow {
    const float *shards[Peers];
    int start[Peers];
    __device__ __forceinline__ float operator[](size_t id) const {
        int rank = 0;
#pragma unroll
        for (int i = 1; i < Peers; ++i) rank += int(id) >= start[i];
        return shards[rank][int(id) - start[rank]];
    }
};
template<bool Indirect = false, class Source = const float *>
__global__ void DraftKernel(Source logits, float *saved, Partial *partials,
        const float *temperatures, float temperature, int vocab, int blocks,
        unsigned long long seed, const unsigned long long *counter,
        const FastllmMtpDraftOutput *outputs = nullptr) {
    int row = blockIdx.y, tile = blockIdx.x, tid = threadIdx.x;
    float *savedRow;
    if constexpr (Indirect) savedRow = outputs[row].logits;
    else savedRow = saved + (size_t)row * vocab;
    float t = temperatures ? temperatures[row] : temperature;
    curandStatePhilox4_32_10_t rng;
    curand_init(seed, ((unsigned long long)row * blocks + tile) * Threads + tid,
                *counter * 4, &rng);
    uint4 noise = curand4(&rng);
    unsigned int randoms[4] = {noise.x, noise.y, noise.z, noise.w};
    Partial local{-INFINITY, 0, -INFINITY, 0x7fffffff};
    float values[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int id = tile * Tile + tid + i * Threads;
        float x = id < vocab ? logits[(size_t)row * vocab + id] / t : -INFINITY;
        values[i] = x;
        if (id < vocab) savedRow[id] = x;
        local.max = fmaxf(local.max, x);
        if (id < vocab && x > -INFINITY) {
            float score = x + Gumbel(randoms[i]);
            if (Better(score, id, local.best, local.token)) {
                local.best = score; local.token = id;
            }
        }
    }
    if (isfinite(local.max)) {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            if (values[i] > -INFINITY) local.sum += expf(values[i] - local.max);
    }
    __shared__ Partial shared[Threads];
    Partial reduced = Reduce(local, shared);
    if (tid == 0) partials[(size_t)row * blocks + tile] = reduced;
}
template<bool Indirect = false, class Feedback = std::nullptr_t>
__global__ void FinishDraftKernel(const Partial *partials, float *lse, int *output,
        float *floatOutput, int blocks, unsigned long long *counter,
        const FastllmMtpDraftOutput *outputs = nullptr, float *peakProbability = nullptr,
        Feedback next = {}) {
    int row = blockIdx.x, tid = threadIdx.x;
    Partial v{-INFINITY, 0, -INFINITY, 0x7fffffff};
    for (int b = tid; b < blocks; b += Threads) {
        Partial p = partials[(size_t)row * blocks + b];
        float m = fmaxf(v.max, p.max);
        v.sum = isfinite(m) ? v.sum * expf(v.max - m) + p.sum * expf(p.max - m) : 0;
        v.max = m;
        if (Better(p.best, p.token, v.best, v.token)) { v.best = p.best; v.token = p.token; }
    }
    __shared__ Partial shared[Threads];
    Partial reduced = Reduce(v, shared);
    if (tid == 0) {
        const float normalizer = reduced.max + logf(reduced.sum);
        const int token = isfinite(reduced.best) ? reduced.token : -1;
        float *peak = Indirect ? outputs[row].peakProbability : (peakProbability ? peakProbability + row : nullptr);
        if (peak) *peak = reduced.sum > 0.f ? 1.f / reduced.sum : 0.f;
        if constexpr (Indirect) {
            *outputs[row].logsumexp = normalizer;
            *outputs[row].token = token;
            if (outputs[row].floatToken) *outputs[row].floatToken = (float)token;
            if (output) output[row] = token;
        } else {
            lse[row] = normalizer;
            output[row] = token;
            if (floatOutput) floatOutput[row] = (float)token;
            if constexpr (!std::is_same_v<Feedback, std::nullptr_t>) {
#pragma unroll
                for (int rank = 0; rank < Feedback::count; ++rank) {
                    *next.tokens[rank] = float(token);
                    *next.positions[rank] = float(next.position);
                    *next.lengths[rank] = next.length;
                }
            }
        }
        // Increment on device so graph replays never repeat the same noise.
        if (row == 0) ++*counter;
    }
}
// Small host token batches travel in the launch packet. CUDA copies kernel
// arguments before returning; no asynchronous reference to caller storage.
struct HostDraftIds { int values[64]{}; };
__device__ __forceinline__ float LoadTargetProb(const float *p, const float *fallbackP,
        const float2 *cuts, int row, int vocab, int token) {
    if (cuts) {
        const float2 cut = cuts[row];
        if (cut.x > 0.f && isfinite(cut.x)) {
            const float v = p[(size_t)row * vocab + token];
            return v >= cut.x ? (cut.y == 0.f ? 1.0f : v * cut.y) : 0.0f;
        }
        return fallbackP[(size_t)row * vocab + token];
    }
    return p[(size_t)row * vocab + token];
}
template<bool Indirect = false, bool Probability = false, bool HostIds = false>
__global__ void AcceptKernel(const float *p, const float *logits, const float *lse,
        const int *draftIds, int *result, int drafts, int vocab, int batch,
        unsigned long long seed, const unsigned long long *counter,
        const FastllmMtpProposalView *proposals = nullptr, HostDraftIds hostIds = {}, const int *live = nullptr,
        const float *fallbackP = nullptr, const float2 *cuts = nullptr) {
    if (threadIdx.x) return;
    int b = blockIdx.x, offset = b * (drafts + 1), accepted = 0;
    const float *qLogits, *qLse;
    const int *ids;
    if constexpr (Indirect) {
        qLogits = proposals[b].logits; qLse = proposals[b].logsumexp;
        ids = proposals[b].tokens;
    } else {
        qLogits = logits + (size_t)b * drafts * vocab;
        qLse = Probability ? nullptr : lse + b * drafts;
        if constexpr (HostIds) ids = hostIds.values + b * drafts;
        else ids = draftIds + b * drafts;
    }
    for (int i = 0; i <= drafts; ++i) result[offset + i] = -1;
    curandStatePhilox4_32_10_t rng;
    InitSmallAcceptanceRng(rng, seed, b, drafts, *counter);
    for (int i = 0; i < (live ? live[b] : drafts); ++i) {
        int token = ids[i];
        if (token < 0 || token >= vocab) break;
        float target = LoadTargetProb(p, fallbackP, cuts, offset + i, vocab, token);
        if constexpr (Probability) {
            float proposal = qLogits[(size_t)i * vocab + token];
            float u = Uniform(curand(&rng));
            // A point-mass target always accepts its own token, even if the
            // stored proposal rounded slightly above one.
            if (!(target > 0 && (target >= proposal || (target == 1.f && isfinite(proposal)) ||
                                u * proposal < target))) break;
        } else {
            float logq = qLogits[(size_t)i * vocab + token] - qLse[i];
            float logp = logf(target);
            float logu = logf(Uniform(curand(&rng)));
            // Subtract first: adding a tiny log(u) to a large negative log(q)
            // can round back to log(q), spuriously rejecting p == q.
            if (!(target > 0 && (logp >= logq || logu < logp - logq))) break;
        }
        result[offset + i] = token; ++accepted;
    }
    result[batch * (drafts + 1) + b] = accepted;
}
template <bool Indirect = false, bool Probability = false>
__global__ void ResidualKernel(const float *p, const float *logits, const float *lse, const int *result,
                               Partial *partials, int drafts, int vocab, int batch, int blocks, unsigned long long seed,
                               const unsigned long long *counter, const FastllmMtpProposalView *proposals = nullptr,
                               const int *live = nullptr, const float *fallbackP = nullptr,
                               const float2 *cuts = nullptr) {
    int b = blockIdx.y, tile = blockIdx.x, tid = threadIdx.x;
    int accepted = result[batch * (drafts + 1) + b];
    const int targetRowIdx = b * (drafts + 1) + accepted;
    const float2 cut = cuts ? cuts[targetRowIdx] : make_float2(0.f, 0.f);
    const bool useCut = cuts && cut.x > 0.f && isfinite(cut.x);
    const float *target = (cuts && !useCut ? fallbackP : p) + (size_t)targetRowIdx * vocab;
    bool bonus = accepted == (live ? live[b] : drafts);
    const float *proposal = nullptr;
    float normalizer = 0;
    if (!bonus) {
        if constexpr (Indirect) {
            proposal = proposals[b].logits + (size_t)accepted * vocab;
            if constexpr (!Probability) normalizer = proposals[b].logsumexp[accepted];
        } else {
            proposal = logits + (size_t)(b * drafts + accepted) * vocab;
            if constexpr (!Probability) normalizer = lse[b * drafts + accepted];
        }
    }
    curandStatePhilox4_32_10_t rng;
    curand_init(seed ^ 0x9e3779b97f4a7c15ULL,
        ((unsigned long long)b * blocks + tile) * Threads + tid, *counter * 4, &rng);
    uint4 noise = curand4(&rng);
    unsigned int randoms[4] = {noise.x, noise.y, noise.z, noise.w};
    Partial local{-INFINITY, 0, -INFINITY, 0x7fffffff};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int token = tile * Tile + tid + i * Threads;
        if (token < vocab) {
            float tp = target[token];
            if (useCut) tp = tp >= cut.x ? (cut.y == 0.f ? 1.0f : tp * cut.y) : 0.0f;
            float logp = logf(tp), score = logp;
            if (!bonus) {
                if constexpr (Probability) score = logf(fmaxf(tp - proposal[token], 0.0f));
                else {
                    float delta = proposal[token] - normalizer - logp;
                    // expm1 retains small positive residuals when p and q are close.
                    score = delta < 0 ? logp + logf(-expm1f(delta)) : -INFINITY;
                }
            }
            score += Gumbel(randoms[i]);
            if (Better(score, token, local.best, local.token)) {
                local.best = score; local.token = token;
            }
        }
    }
    __shared__ Partial shared[Threads];
    Partial reduced = Reduce(local, shared);
    if (tid == 0) partials[(size_t)b * blocks + tile] = reduced;
}
__global__ void AcceptAndResidualSingletonKernel(const float *p, const float *fallbackP, const float2 *cuts,
        const float *q, HostDraftIds hostIds, int *result, Partial *partials,
        int drafts, int vocab, int blocks, unsigned long long seed, const unsigned long long *counter) {
    const int tile = blockIdx.x, tid = threadIdx.x;
    __shared__ int s_accepted;
    if (tid == 0) {
        int accepted = 0;
        if (tile == 0) {
            for (int i = 0; i <= drafts; ++i) result[i] = -1;
        }
        curandStatePhilox4_32_10_t rng;
        InitSmallAcceptanceRng(rng, seed, 0, drafts, *counter);
        for (int i = 0; i < drafts; ++i) {
            const int token = hostIds.values[i];
            if (token < 0 || token >= vocab) break;
            const float target = LoadTargetProb(p, fallbackP, cuts, i, vocab, token);
            const float proposal = q[(size_t)i * vocab + token];
            const float u = Uniform(curand(&rng));
            if (!(target > 0 && (target >= proposal || (target == 1.f && isfinite(proposal)) ||
                                u * proposal < target))) break;
            if (tile == 0) result[i] = token;
            ++accepted;
        }
        if (tile == 0) result[drafts + 1] = accepted;
        s_accepted = accepted;
    }
    __syncthreads();
    const int accepted = s_accepted;
    const bool bonus = accepted == drafts;
    const float2 cut = cuts ? cuts[accepted] : make_float2(0.f, 0.f);
    const bool useCut = cuts && cut.x > 0.f && isfinite(cut.x);
    const float *target = (cuts && !useCut ? fallbackP : p) + (size_t)accepted * vocab;
    const float *proposal = bonus ? nullptr : q + (size_t)accepted * vocab;
    curandStatePhilox4_32_10_t rng;
    curand_init(seed ^ 0x9e3779b97f4a7c15ULL, (unsigned long long)tile * Threads + tid, *counter * 4, &rng);
    uint4 noise = curand4(&rng);
    unsigned int randoms[4] = {noise.x, noise.y, noise.z, noise.w};
    Partial local{-INFINITY, 0, -INFINITY, 0x7fffffff};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int token = tile * Tile + tid + i * Threads;
        if (token < vocab) {
            float tp = target[token];
            if (useCut) tp = tp >= cut.x ? (cut.y == 0.f ? 1.0f : tp * cut.y) : 0.0f;
            float score = bonus ? logf(tp) : logf(fmaxf(tp - proposal[token], 0.0f));
            score += Gumbel(randoms[i]);
            if (Better(score, token, local.best, local.token)) {
                local.best = score; local.token = token;
            }
        }
    }
    __shared__ Partial shared[Threads];
    Partial reduced = Reduce(local, shared);
    if (tid == 0) partials[tile] = reduced;
}
__global__ void FinishResidualKernel(const Partial *partials, int *result,
        int drafts, int batch, int blocks, unsigned long long *counter) {
    int b = blockIdx.x, tid = threadIdx.x;
    Partial local{-INFINITY, 0, -INFINITY, 0x7fffffff};
    for (int i = tid; i < blocks; i += Threads) {
        Partial p = partials[(size_t)b * blocks + i];
        if (Better(p.best, p.token, local.best, local.token)) { local.best = p.best; local.token = p.token; }
    }
    __shared__ Partial shared[Threads];
    Partial reduced = Reduce(local, shared);
    if (tid == 0) {
        int accepted = result[batch * (drafts + 1) + b];
        result[b * (drafts + 1) + accepted] = isfinite(reduced.best) ? reduced.token : -1;
        if (b == 0) ++*counter;
    }
}
// If the sampler left a correction empty, renormalize valid probabilities in
// FP64 and reuse the original acceptance draw. A missing bonus uses p directly.
__device__ int RecoverRoundedResidualRow(const float *p, const float *q, int token,
        int vocab, int row, int step, int drafts, unsigned long long seed,
        const unsigned long long *counter, const float *fallbackP = nullptr,
        const float2 *cutPtr = nullptr) {
    const int tid = threadIdx.x;
    const float2 cut = cutPtr ? *cutPtr : make_float2(0.f, 0.f);
    const bool useCut = cutPtr && cut.x > 0.f && isfinite(cut.x);
    const float *pRow = (cutPtr && !useCut) ? fallbackP : p;
    auto evalP = [&](int idx) -> float {
        const float v = pRow[idx];
        return useCut ? (v >= cut.x ? (cut.y == 0.f ? 1.0f : v * cut.y) : 0.0f) : v;
    };
    double2 sums = make_double2(0, 0);
    // Select the largest p/q using exact products of two FP32 values. This
    // also handles a target-only token (positive p and zero q).
    auto betterRatio = [](float2 a, float2 b) {
        return a.x > 0.f && (b.x <= 0.f || double(a.x) * b.y > double(b.x) * a.y);
    };
    float2 pivot = make_float2(0, 0);
    for (int i = tid; i < vocab; i += Threads) {
        const float x = evalP(i), y = q ? q[i] : 0.f;
        sums.x += isfinite(x) && x >= 0.f ? double(x) : NAN;
        sums.y += isfinite(y) && y >= 0.f ? double(y) : NAN;
        const float2 pair = make_float2(x, y);
        if (q && betterRatio(pair, pivot)) pivot = pair;
    }
    __shared__ double2 totals[Threads];
    __shared__ float2 peaks[Threads];
    totals[tid] = sums;
    peaks[tid] = pivot;
    __syncthreads();
    for (int stride = Threads / 2; stride; stride >>= 1) {
        if (tid < stride) {
            totals[tid].x += totals[tid + stride].x;
            totals[tid].y += totals[tid + stride].y;
            if (betterRatio(peaks[tid + stride], peaks[tid])) peaks[tid] = peaks[tid + stride];
        }
        __syncthreads();
    }
    const double ps = totals[0].x, qs = totals[0].y;
    if (!(ps > 0) || (q && (!(qs > 0) || token < 0 || token >= vocab || !(q[token] > 0)))) {
        if (!tid) printf("[DSpark] Invalid correction distribution: row=%d step=%d draft=%d p_sum=%.17g q_sum=%.17g p_id=%.9g q_id=%.9g\n",
            row, step, token, ps, qs, token >= 0 && token < vocab ? evalP(token) : -1.f,
            q && token >= 0 && token < vocab ? q[token] : -1.f);
        return -1;
    }
    pivot = peaks[0];
    // Subtract the common peak before summing. The deficits are nonnegative,
    // so even a tail smaller than an ULP of sum(p) or sum(q) survives.
    // p_i * sum(deficit) - sum(p) * deficit_i is exactly
    // pivot.p * (p_i * sum(q) - q_i * sum(p)), with a common positive scale.
    auto deficit = [&](int i) {
        return __dmul_rn(pivot.x, q[i]) - __dmul_rn(pivot.y, evalP(i));
    };
    __shared__ double deficits[Threads];
    if (q) {
        double part = 0;
        for (int i = tid; i < vocab; i += Threads) part += deficit(i);
        deficits[tid] = part;
        __syncthreads();
        for (int stride = Threads / 2; stride; stride >>= 1) {
            if (tid < stride) deficits[tid] += deficits[tid + stride];
            __syncthreads();
        }
    }
    auto residualMass = [&](int i) {
        return __dmul_rn(evalP(i), deficits[0]) - __dmul_rn(ps, deficit(i));
    };
    const unsigned long long round = counter ? *counter - 1 : 0;
    bool accept = false;
    if (q && tid == 0) {
        curandStatePhilox4_32_10_t rng;
        if (counter) InitSmallAcceptanceRng(rng, seed, row, drafts, round);
        else curand_init(seed, row, 0, &rng);
        float u = 0;
        for (int i = 0; i <= step; ++i) u = counter ? Uniform(curand(&rng)) : curand_uniform(&rng);
        const double difference = residualMass(token);
        const double proposal = double(q[token]) * ps * pivot.x;
        // Emit the token as the correction. The already submitted KV prefix stays valid.
        accept = evalP(token) > 0 && (difference >= 0 || (1.0 - u) * proposal > -difference);
    }
    if (__syncthreads_or(accept)) return token;
    curandStatePhilox4_32_10_t rng;
    curand_init(seed ^ 0x1571c9d23eacf083ULL, (uint64_t)row * Threads + tid, round * 4, &rng);
    Partial best{-INFINITY, 0, -INFINITY, INT_MAX};
    for (int i = tid; i < vocab; i += Threads) {
        const double residual = q ? residualMass(i) : double(evalP(i));
        if (residual <= 0) continue;
        const float score = float(log(residual)) + Gumbel(curand(&rng));
        if (Better(score, i, best.best, best.token)) { best.best = score; best.token = i; }
    }
    __shared__ Partial shared[Threads];
    best = Reduce(best, shared);
    return isfinite(best.best) ? best.token : -1;
}

__global__ void RecoverRoundedResidual(const float *p, const float *q, const int *id,
        int *result, int vocab, int row, int step, int drafts, unsigned long long seed,
        const unsigned long long *counter, const float *fallbackP = nullptr, const float2 *cuts = nullptr) {
    const int next = RecoverRoundedResidualRow(p, q, *id, vocab, row, step, drafts, seed, counter, fallbackP, cuts);
    if (threadIdx.x == 0) *result = next;
}

// Finalize rare rounded rows on the producer stream before either the host or
// an early draft consumer borrows the results. Host IDs travel in the launch packet.
__global__ void FinalizeSmallProbabilityRows(const float *p, const float *q, HostDraftIds ids,
        int *results, int batch, int drafts, int vocab, unsigned long long seed,
        const unsigned long long *counter, const float *fallbackP = nullptr, const float2 *cuts = nullptr) {
    const int row = blockIdx.x;
    const int step = results[batch * (drafts + 1) + row];
    if (step < 0 || step >= drafts) return;
    const size_t target = size_t(row) * (drafts + 1) + step;
    if (results[target] != -1) return;
    const size_t proposal = size_t(row) * drafts + step;
    const int next = RecoverRoundedResidualRow(p + target * vocab, q + proposal * vocab,
        ids.values[proposal], vocab, row, step, drafts, seed, counter,
        fallbackP ? fallbackP + target * vocab : nullptr, cuts ? cuts + target : nullptr);
    if (threadIdx.x == 0) results[target] = next;
}
__global__ void FinalizeRelayRows(const float *p, const float *q, const int *ids, int *results,
        int batch, int drafts, int vocab, unsigned long long seed, const int *caps,
        const float *fallbackP = nullptr, const float2 *cuts = nullptr) {
    const int row = blockIdx.x;
    int *prefix = results + batch * (drafts + 1) + row;
    __shared__ int remaining;
    int step;
    if (caps) {
        if (!threadIdx.x) {
            remaining = *prefix;
            if (remaining > caps[row]) {
                // The cutoff token is already accepted. Publish only its predecessors as KV.
                *prefix = caps[row];
                remaining = -1;
            }
        }
        __syncthreads();
        step = remaining;
    } else step = *prefix;
    if (step < 0 || step > drafts) return;
    const size_t target = size_t(row) * (drafts + 1) + step;
    if (results[target] != -1) return;
    const size_t proposal = size_t(row) * drafts + step;
    const bool bonus = step == drafts;
    const int next = RecoverRoundedResidualRow(p + target * vocab, bonus ? nullptr : q + proposal * vocab,
        bonus ? -1 : ids[proposal], vocab, row, step, drafts, seed, nullptr,
        fallbackP ? fallbackP + target * vocab : nullptr, cuts ? cuts + target : nullptr);
    if (!threadIdx.x) results[target] = next;
}
} // namespace

bool FastllmCudaMtpFinalizeRelayRows(const float *p, const float *q, const int *ids, int *results,
        int batch, int drafts, int vocab, unsigned long long seed, const int *caps,
        const float *fallbackP, const void *cuts) {
    FinalizeRelayRows<<<batch, Threads, 0, cudaStreamPerThread>>>(p, q, ids, results, batch, drafts, vocab, seed, caps,
        fallbackP, static_cast<const float2 *>(cuts));
    return cudaGetLastError() == cudaSuccess;
}

__global__ void FinishAndFinalizeSingletonResidualKernel(const Partial *partials, const float *p, const float *q,
        HostDraftIds ids, int *result, int drafts, int vocab, int blocks, unsigned long long seed,
        unsigned long long *counter, const float *fallbackP = nullptr, const float2 *cuts = nullptr,
        const int *caps = nullptr) {
    int tid = threadIdx.x;
    Partial local{-INFINITY, 0, -INFINITY, 0x7fffffff};
    for (int i = tid; i < blocks; i += Threads) {
        Partial v = partials[i];
        if (Better(v.best, v.token, local.best, local.token)) { local.best = v.best; local.token = v.token; }
    }
    __shared__ Partial shared[Threads];
    Partial reduced = Reduce(local, shared);
    __shared__ int accepted, nextToken, capped;
    if (tid == 0) {
        accepted = result[drafts + 1];
        capped = (caps && accepted > caps[0]) ? 1 : 0;
        if (capped) {
            result[drafts + 1] = caps[0];
            nextToken = result[caps[0]];
        } else {
            nextToken = isfinite(reduced.best) ? reduced.token : -1;
            result[accepted] = nextToken;
        }
        ++*counter;
    }
    __syncthreads();
    if (!capped && nextToken == -1 && accepted >= 0 && accepted <= drafts) {
        const bool bonus = accepted == drafts;
        const int recovered = RecoverRoundedResidualRow(p + size_t(accepted) * vocab,
            bonus ? nullptr : q + size_t(accepted) * vocab, bonus ? -1 : ids.values[accepted],
            vocab, 0, accepted, drafts, seed, counter,
            fallbackP ? fallbackP + size_t(accepted) * vocab : nullptr, cuts ? cuts + accepted : nullptr);
        if (tid == 0) result[accepted] = recovered;
    }
}

bool FastllmCudaMtpRecoverRoundedResidual(const float *p, const float *q, const int *ids,
        int *deviceOutput, int &output, int row, int step, int drafts, int vocab,
        unsigned long long seed, const unsigned long long *counter,
        const float *fallbackP, const void *cuts) {
    if (!p || !q || !ids || !deviceOutput || row < 0 || step < 0 || step >= drafts || vocab <= 0) return false;
    const size_t target = size_t(row) * (drafts + 1) + step;
    const size_t proposal = size_t(row) * drafts + step;
    const auto *typedCuts = static_cast<const float2 *>(cuts);
    RecoverRoundedResidual<<<1, Threads, 0, cudaStreamPerThread>>>(p + target * vocab,
        q + proposal * vocab, ids + proposal, deviceOutput + target, vocab, row, step, drafts, seed, counter,
        fallbackP ? fallbackP + target * vocab : nullptr, typedCuts ? typedCuts + target : nullptr);
    return cudaGetLastError() == cudaSuccess &&
        cudaMemcpyAsync(&output, deviceOutput + target, sizeof(int), cudaMemcpyDeviceToHost,
                        cudaStreamPerThread) == cudaSuccess && cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess &&
        output >= 0 && output < vocab;
}

size_t FastllmCudaMtpGraphRejectBytes(int batch, int vocab) {
    return size_t(batch) * ((vocab + Tile - 1) / Tile) * sizeof(Partial);
}

void FastllmCudaMtpGraphReject(const float *p, const float *q, const int *tokens, int *result, void *scratch, int batch,
                               int drafts, int vocab, const int *live, uint64_t seed, unsigned long long *counter) {
    auto *partials = static_cast<Partial *>(scratch);
    const int blocks = (vocab + Tile - 1) / Tile;
    AcceptKernel<false, true><<<batch, 32, 0, cudaStreamPerThread>>>(p, q, nullptr, tokens, result, drafts, vocab,
                                                                     batch, seed, counter, nullptr, {}, live);
    ResidualKernel<false, true><<<dim3(blocks, batch), Threads, 0, cudaStreamPerThread>>>(
        p, q, nullptr, result, partials, drafts, vocab, batch, blocks, seed, counter, nullptr, live);
    FinishResidualKernel<<<batch, Threads, 0, cudaStreamPerThread>>>(partials, result, drafts, batch, blocks, counter);
}

bool FastllmCudaMtpSampleDraftSubset(const float *logits, const int *rows, int vocab,
        float temperature, const FastllmMtpDraftOutput &out) {
    if (!logits || !rows || !out.logits || !out.logsumexp || !out.token ||
        !(temperature > 0.f) || !std::isfinite(temperature) || vocab <= 0) return false;
    auto &ws = GetWorkspace();
    const int blocks = (vocab + Tile - 1) / Tile;
    if (!ws.Prepare(blocks, 0)) return false;
    DraftKernel<false><<<blocks, Threads, 0, cudaStreamPerThread>>>(
        DraftSubsetRow{logits, rows}, out.logits, ws.partials, nullptr,
        temperature, vocab, blocks, ws.seed, ws.counter);
    FinishDraftKernel<false><<<1, Threads, 0, cudaStreamPerThread>>>(
        ws.partials, out.logsumexp, out.token, out.floatToken, blocks, ws.counter, nullptr, out.peakProbability);
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaMtpSampleDraftLogits(const float *logits, float *saved, float *lse,
        int *output, float *floatOutput, const float *temperatures, int batch, int vocab, float *peakProbability) {
    if (!logits || !saved || !lse || !output || !temperatures || batch <= 0 || vocab <= 0) return false;
    auto &ws = GetWorkspace();
    int blocks = (vocab + Tile - 1) / Tile;
    bool uniform = false;
    if (!ws.Prepare((size_t)batch * blocks, 0) ||
        !ws.SetTemperatures(temperatures, batch, uniform)) return false;
    DraftKernel<false><<<dim3(blocks, batch), Threads, 0, cudaStreamPerThread>>>(
        logits, saved, ws.partials, uniform ? nullptr : ws.temperatures,
        temperatures[0], vocab, blocks, ws.seed, ws.counter);
    FinishDraftKernel<false><<<batch, Threads, 0, cudaStreamPerThread>>>(
        ws.partials, lse, output, floatOutput, blocks, ws.counter, nullptr, peakProbability);
    return cudaGetLastError() == cudaSuccess;
}

template<int Peers>
static bool SampleDraftShards(const FastllmMtpDraftShard *shards, const FastllmMtpDraftOutput &out,
                              float temperature, int vocab, int *hostToken, const FastllmMtpDraftStep *next) {
    if (!shards || shards[0].start || !out.logits || !out.logsumexp || !out.token ||
        !(temperature > 0.f) || !std::isfinite(temperature) || vocab <= 0) return false;
    DraftShardRow<Peers> row{};
    DraftFeedback<Peers> feedback{};
    for (int r = 0; r < Peers; ++r) {
        const auto &s = shards[r];
        if (!s.logits || s.start >= (r + 1 == Peers ? vocab : shards[r + 1].start)) return false;
        row.shards[r] = s.logits;
        row.start[r] = s.start;
        if (next) {
            if (!s.token || !s.position || !s.length) return false;
            feedback.tokens[r] = s.token;
            feedback.positions[r] = s.position;
            feedback.lengths[r] = s.length;
        }
    }
    auto &ws = GetWorkspace();
    const int blocks = (vocab + Tile - 1) / Tile;
    if (!ws.Prepare(blocks, 1)) return false;
    // Keep the global token IDs and Philox sequence of the contiguous sampler.
    DraftKernel<false><<<blocks, Threads, 0, cudaStreamPerThread>>>(
        row, out.logits, ws.partials, nullptr, temperature, vocab, blocks, ws.seed, ws.counter);
    if (next) {
        feedback.position = next->position;
        feedback.length = next->length;
        FinishDraftKernel<false><<<1, Threads, 0, cudaStreamPerThread>>>(
            ws.partials, out.logsumexp, out.token, out.floatToken, blocks, ws.counter, nullptr, out.peakProbability, feedback);
    } else {
        FinishDraftKernel<false><<<1, Threads, 0, cudaStreamPerThread>>>(
            ws.partials, out.logsumexp, out.token, out.floatToken, blocks, ws.counter, nullptr, out.peakProbability);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    if (!hostToken) return true;
    if (cudaMemcpyAsync(ws.hostResults, out.token, sizeof(int), cudaMemcpyDeviceToHost, cudaStreamPerThread) != cudaSuccess ||
        cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) return false;
    *hostToken = ws.hostResults[0];
    return true;
}

bool FastllmCudaMtpSampleDraftShards(const FastllmMtpDraftShard *shards, int count, const FastllmMtpDraftOutput &out,
                                    float temperature, int vocab, int *hostToken, const FastllmMtpDraftStep *next) {
    if (count == 2) return SampleDraftShards<2>(shards, out, temperature, vocab, hostToken, next);
    if (count == 4) return SampleDraftShards<4>(shards, out, temperature, vocab, hostToken, next);
    return false;
}

#ifndef USE_ROCM
namespace {
constexpr int MassTiles = 32;
static_assert(FastllmCudaLogitsTopKCapacity >= 32, "MTP needs one warp of sorted candidates");
template<int Peers> struct MtpTargetShards { FastllmMtpVerifyShard parts[Peers]; };

__device__ float MtpWarpSum(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(0xffffffff, x, i);
    return x;
}

__global__ void MtpShardMass(const float *logits, const FastllmCudaTopKCandidate *top,
                             float *mass, int width) {
    int row = blockIdx.y, tile = blockIdx.x;
    float maxLogit = top[row * FastllmCudaLogitsTopKCapacity].score;
    float sum = 0;
    for (int i = tile * blockDim.x + threadIdx.x; i < width; i += MassTiles * blockDim.x)
        sum += expf(logits[row * width + i] - maxLogit);
    sum = MtpWarpSum(sum);
    __shared__ float warps[8];
    if (!(threadIdx.x & 31)) warps[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float total = MtpWarpSum(threadIdx.x < 8 ? warps[threadIdx.x] : 0.f);
        if (!threadIdx.x) mass[row * MassTiles + tile] = total;
    }
}

// One warp per sorted shard. Compute each candidate's global
// rank by lower_bound, keeping a spare entry to detect ambiguous cutoffs.
template<int VerifyPeers>
__global__ void MtpVerifyCandidates(MtpTargetShards<VerifyPeers> src, FastllmMtpProposalView q,
        int vocab, int rows, int k, float topP, unsigned long long seed, unsigned long long round, int *results) {
    const int row = blockIdx.x, tid = threadIdx.x, rank = tid >> 5, lane = tid & 31;
    const auto shard = src.parts[rank];
    auto c = shard.top[row * FastllmCudaLogitsTopKCapacity + lane];
    const float sum = MtpWarpSum(shard.mass[row * MassTiles + lane]);
    __shared__ float maxima[VerifyPeers], masses[VerifyPeers];
    __shared__ FastllmCudaTopKCandidate local[VerifyPeers * 32], sorted[32];
    if (lane == 0) {
        maxima[rank] = c.score;
        masses[rank] = sum;
    }
    // A missing, padded or nonfinite candidate uses the dense verifier.
    const int end = rank + 1 == VerifyPeers ? vocab : src.parts[rank + 1].start;
    if (__syncthreads_or(c.token < 0 || c.token >= end - shard.start || !isfinite(c.score) || !isfinite(sum))) {
        if (!tid) results[row] = results[rows + row] = -1;
        return;
    }
    c.token += shard.start;
    local[tid] = c;
    __syncthreads();
    int order = lane;
#pragma unroll
    for (int r = 0; r < VerifyPeers; ++r) {
        if (rank == r) continue;
        int n = 0;
#pragma unroll
        for (int bit = 16; bit; bit >>= 1) {
            const auto v = local[32 * r + n + bit - 1];
            if (Better(v.score, v.token, c.score, c.token)) n += bit;
        }
        if (n == 31) {
            const auto v = local[32 * r + 31];
            n += Better(v.score, v.token, c.score, c.token);
        }
        order += n;
    }
    if (order < 32) sorted[order] = c;
    __syncthreads();
    if (rank) return;
    const float maximum = sorted[0].score;
    float total = 0;
#pragma unroll
    for (int r = 0; r < VerifyPeers; ++r) total += masses[r] * expf(maxima[r] - maximum);
    c = sorted[lane];
    const float weight = expf(c.score - maximum);
    float prefix = weight;
#pragma unroll
    for (int i = 1; i < 32; i *= 2) {
        float add = __shfl_up_sync(0xffffffff, prefix, i);
        if (lane >= i) prefix += add;
    }
    const unsigned mask = __ballot_sync(0xffffffff, prefix >= topP * total);
    const int keep = mask ? min(k, __ffs(mask)) : k;
    const bool near = topP < 1.f && lane < k - 1 && fabsf(prefix - topP * total) < 2.e-6f * total;
    if (__any_sync(0xffffffff, near) || !(total > 0) ||
        sorted[keep - 1].score - sorted[keep].score < 2.e-6f) {
        if (lane == 0) results[row] = results[rows + row] = -1;
        return;
    }
    const bool bonus = row == rows - 1;
    const int draft = bonus ? -1 : q.tokens[row];
    const float norm = __shfl_sync(0xffffffff, prefix, keep - 1);
    const float logp = lane < keep ? logf(weight / norm) : -INFINITY;
    float score = logp;
    bool accept = false;
    if (!bonus) {
        float logq = q.logits[size_t(row) * vocab + c.token] - q.logsumexp[row];
        curandStatePhilox4_32_10_t rng;
        InitSmallAcceptanceRng(rng, seed, row, rows - 1, round);
        accept = draft == c.token && isfinite(logp) &&
            (logp >= logq || logf(Uniform(curand(&rng))) < logp - logq);
        float delta = logq - logp;
        score = delta < 0 ? logp + logf(-expm1f(delta)) : -INFINITY;
    }
    const bool accepted = __any_sync(0xffffffff, accept);
    curandStatePhilox4_32_10_t rng;
    curand_init(seed ^ 0x9e3779b97f4a7c15ULL, tid + row * 32, round * 4, &rng);
    score += Gumbel(curand(&rng));
    int token = c.token;
#pragma unroll
    for (int i = 16; i; i >>= 1) {
        float v = __shfl_down_sync(0xffffffff, score, i);
        int id = __shfl_down_sync(0xffffffff, token, i);
        if (Better(v, id, score, token)) { score = v; token = id; }
    }
    if (!lane) {
        results[row] = accepted ? draft : (isfinite(score) ? token : -1);
        results[rows + row] = accepted;
    }
}
}

bool FastllmCudaMtpCanVerifyShards(int count, int rows, int topK, float topP) {
    // One warp merges the global prefix, with one spare candidate for ties.
    return (count == 2 || count == 4) && rows >= 2 && rows <= 9 && topK > 0 && topK < 32 && topP > 0 && topP <= 1;
}

bool FastllmCudaMtpPrepareVerifyShard(FastllmMtpVerifyShard &out, const float *logits, int start,
        int width, int rows, const FastllmCudaTopKCandidate *top, void *scratch, size_t bytes) {
    out = {};
    if (!logits || !top || !scratch || start < 0 || rows < 2 || rows > 9 || width < FastllmCudaLogitsTopKCapacity ||
        width > INT_MAX / rows || bytes < rows * MassTiles * sizeof(float)) return false;
    float *mass = static_cast<float *>(scratch);
    MtpShardMass<<<dim3(MassTiles, rows), 256, 0, cudaStreamPerThread>>>(logits, top, mass, width);
    if (cudaGetLastError() != cudaSuccess) return false;
    out = {top, mass, start};
    return true;
}

bool FastllmCudaMtpVerifyShards(const FastllmMtpVerifyShard *shards, int count,
        FastllmMtpProposalView q, int vocab, int rows, int topK, float topP, int *tokens, int &accepted) {
    if (!FastllmCudaMtpCanVerifyShards(count, rows, topK, topP) ||
        !shards || !q.logits || !q.logsumexp || !q.tokens || !tokens) return false;
    for (int r = 0; r < count; ++r) {
        if (!shards[r].top || !shards[r].mass || shards[r].start >= vocab ||
            (r ? shards[r].start <= shards[r - 1].start : shards[r].start != 0)) return false;
    }
    auto &ws = GetWorkspace();
    if (!ws.Prepare(0, rows * 2)) return false;
    auto launch = [&](auto src) {
        constexpr int peers = std::extent_v<decltype(src.parts)>;
        std::copy_n(shards, peers, src.parts);
        MtpVerifyCandidates<<<rows, peers * 32, 0, cudaStreamPerThread>>>(src, q, vocab, rows, topK, topP,
            ws.seed ^ 0xab24723ee358a641ULL, ws.verifyRound++, ws.results);
    };
    if (count == 2) launch(MtpTargetShards<2>{});
    else launch(MtpTargetShards<4>{});
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(ws.hostResults, ws.results, rows * 2 * sizeof(int), cudaMemcpyDeviceToHost,
                        cudaStreamPerThread) != cudaSuccess || cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess)
        return false;
    // Decide on fallback independently of the randomly accepted prefix.
    for (int i = 0; i < rows; ++i) if (ws.hostResults[i] < 0) return false;
    accepted = 0;
    while (accepted < rows - 1 && ws.hostResults[rows + accepted]) ++accepted;
    std::copy_n(ws.hostResults, accepted + 1, tokens);
    return true;
}

#endif

bool FastllmCudaMtpReserveSmallRejection(int vocab) {
    const size_t blocks = (size_t(vocab) + Tile - 1) / Tile;
    // Small rejection supports up to eight proposals plus the bonus and count.
    return GetWorkspace().Prepare(kFastllmMtpSmallRejectionMaxBatch * blocks,
                                  kFastllmMtpSmallRejectionMaxBatch * (8 + 2));
}

template<bool Probability, bool HostIds = false>
static bool FastllmMtpReject(const float *p, const float *logits,
        const float *lse, const int *draftIds, int *output, int *accepted,
        int batch, int drafts, int vocab,
        void (*enqueue)(const int *, void *) = nullptr, void *context = nullptr,
        const float *fallbackP = nullptr, const float2 *cuts = nullptr) {
    if (!p || !logits || (!Probability && !lse) || !draftIds || !output || !accepted ||
        batch <= 0 || drafts <= 0 || drafts > 8 || vocab <= 0) return false;
    auto &ws = GetWorkspace();
    int blocks = (vocab + Tile - 1) / Tile, count = batch * (drafts + 2);
    if (FastllmMtpUsesSmallRejection(batch, drafts, vocab)) {
        // A new caller thread can take over rank zero after model warmup.
        if (!FastllmCudaMtpReserveSmallRejection(vocab)) return false;
    } else if (!ws.Prepare((size_t)batch * blocks, count)) return false;
    HostDraftIds hostIds;
    if constexpr (HostIds) {
        if (batch > int(sizeof(hostIds.values) / sizeof(int)) / drafts) return false;
        std::copy_n(draftIds, batch * drafts, hostIds.values);
    }
    if constexpr (HostIds && Probability) {
        if (batch == 1) {
            AcceptAndResidualSingletonKernel<<<blocks, Threads, 0, cudaStreamPerThread>>>(
                p, fallbackP, cuts, logits, hostIds, ws.results, ws.partials,
                drafts, vocab, blocks, ws.seed, ws.counter);
            FinishAndFinalizeSingletonResidualKernel<<<1, Threads, 0, cudaStreamPerThread>>>(
                ws.partials, p, logits, hostIds, ws.results, drafts, vocab, blocks, ws.seed, ws.counter,
                fallbackP, cuts);
        } else {
            AcceptKernel<false, true, true><<<batch, 32, 0, cudaStreamPerThread>>>(p, logits, lse,
                nullptr, ws.results, drafts, vocab, batch, ws.seed, ws.counter, nullptr, hostIds, nullptr,
                fallbackP, cuts);
            ResidualKernel<false, true><<<dim3(blocks, batch), Threads, 0, cudaStreamPerThread>>>(
                p, logits, lse, ws.results, ws.partials, drafts, vocab, batch, blocks, ws.seed, ws.counter,
                nullptr, nullptr, fallbackP, cuts);
            FinishResidualKernel<<<batch, Threads, 0, cudaStreamPerThread>>>(
                ws.partials, ws.results, drafts, batch, blocks, ws.counter);
            FinalizeSmallProbabilityRows<<<batch, Threads, 0, cudaStreamPerThread>>>(p, logits, hostIds,
                ws.results, batch, drafts, vocab, ws.seed, ws.counter, fallbackP, cuts);
        }
    } else {
        AcceptKernel<false, Probability, HostIds><<<batch, 32, 0, cudaStreamPerThread>>>(p, logits, lse,
            HostIds ? nullptr : draftIds, ws.results, drafts, vocab, batch, ws.seed, ws.counter, nullptr, hostIds);
        ResidualKernel<false, Probability><<<dim3(blocks, batch), Threads, 0, cudaStreamPerThread>>>(
            p, logits, lse, ws.results, ws.partials, drafts, vocab, batch, blocks, ws.seed, ws.counter);
        FinishResidualKernel<<<batch, Threads, 0, cudaStreamPerThread>>>(
            ws.partials, ws.results, drafts, batch, blocks, ws.counter);
    }
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(ws.hostResults, ws.results, count * sizeof(int), cudaMemcpyDeviceToHost,
            cudaStreamPerThread) != cudaSuccess) return false;
    if (enqueue) {
        // Join only the result export; the callback may queue context work on
        // this stream. Its request owner separately fences those consumers.
        if (cudaEventRecord(ws.resultReady, cudaStreamPerThread) != cudaSuccess) return false;
        enqueue(ws.results + batch * (drafts + 1), context);
        if (cudaEventSynchronize(ws.resultReady) != cudaSuccess) return false;
    } else if (cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) return false;
    std::copy_n(ws.hostResults, batch * (drafts + 1), output);
    std::copy_n(ws.hostResults + batch * (drafts + 1), batch, accepted);
    for (int b = 0; b < batch; ++b) {
        if (accepted[b] < 0 || accepted[b] > drafts) return false;
        if constexpr (Probability && !HostIds) {
            int &next = output[b * (drafts + 1) + accepted[b]];
            if (next == -1 && accepted[b] < drafts &&
                !FastllmCudaMtpRecoverRoundedResidual(p, logits, draftIds, ws.results, next,
                    b, accepted[b], drafts, vocab, ws.seed, ws.counter)) return false;
        }
        for (int i = 0; i <= accepted[b]; ++i)
            if (output[b * (drafts + 1) + i] < 0 || output[b * (drafts + 1) + i] >= vocab) return false;
    }
    return true;
}

bool FastllmCudaMtpRejectionFromProbs(const float *p, const float *logits,
        const float *lse, const int *draftIds, int *output, int *accepted,
        int batch, int drafts, int vocab) {
    return FastllmMtpReject<false>(p, logits, lse, draftIds, output, accepted, batch, drafts, vocab);
}

bool FastllmCudaMtpRejectionFromProbabilities(const float *p, const float *q,
        const int *draftIds, int *output, int *accepted, int batch, int drafts, int vocab) {
    return FastllmMtpReject<true>(p, q, nullptr, draftIds, output, accepted, batch, drafts, vocab);
}

const int *FastllmCudaMtpSmallResultRows(const int *accepted,int batch,int drafts) {
    if (!accepted || batch <= 0 || drafts < 1 || drafts > 8) return nullptr;
    auto &ws = GetWorkspace();
    const size_t tokens = size_t(batch) * (drafts + 1);
    return ws.results && tokens + batch <= ws.resultCapacity && ws.results + tokens == accepted
        ? ws.results : nullptr;
}

bool FastllmCudaMtpRejectionFromHostProbabilities(const float *p, const float *q,
        const int *draftIds, int *output, int *accepted, int batch, int drafts, int vocab,
        void (*enqueue)(const int *, void *), void *context,
        const float *fallbackP, const void *topPCuts) {
    return FastllmMtpReject<true, true>(p, q, nullptr, draftIds, output, accepted, batch, drafts, vocab,
        enqueue, context, fallbackP, static_cast<const float2 *>(topPCuts));
}

bool FastllmCudaMtpSingletonRelay(const float *p, const float *q,
        const int *draftIds, int *deviceResults, int drafts, int vocab,
        const float *fallbackP, const void *topPCuts, const int *caps) {
    if (!p || !q || !draftIds || !deviceResults || drafts <= 0 || drafts > 8 || vocab <= 0) return false;
    if (!FastllmCudaMtpReserveSmallRejection(vocab)) return false;
    auto &ws = GetWorkspace();
    const int blocks = (vocab + Tile - 1) / Tile;
    HostDraftIds hostIds;
    std::copy_n(draftIds, drafts, hostIds.values);
    const auto *cuts = static_cast<const float2 *>(topPCuts);
    AcceptAndResidualSingletonKernel<<<blocks, Threads, 0, cudaStreamPerThread>>>(
        p, fallbackP, cuts, q, hostIds, deviceResults, ws.partials,
        drafts, vocab, blocks, ws.seed, ws.counter);
    FinishAndFinalizeSingletonResidualKernel<<<1, Threads, 0, cudaStreamPerThread>>>(
        ws.partials, p, q, hostIds, deviceResults, drafts, vocab, blocks, ws.seed, ws.counter,
        fallbackP, cuts, caps);
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaMtpSampleDraftLogitsBatch(const float *logits,
        const FastllmMtpDraftOutput *outputs, const float *temperatures,
        int *hostTokens, int batch, int vocab) {
    if (!logits || !outputs || !temperatures || batch <= 0 || vocab <= 0) return false;
    for (int b = 0; b < batch; ++b)
        if (!outputs[b].logits || !outputs[b].logsumexp || !outputs[b].token) return false;
    auto &ws = GetWorkspace();
    int blocks = (vocab + Tile - 1) / Tile;
    bool uniform = false;
    if (!ws.Prepare((size_t)batch * blocks, hostTokens ? batch : 0) ||
        !ws.SetTemperatures(temperatures, batch, uniform) ||
        !ws.SetDescriptors(outputs, (size_t)batch * sizeof(*outputs))) return false;
    auto *deviceOutputs = static_cast<const FastllmMtpDraftOutput*>(ws.descriptors);
    DraftKernel<true><<<dim3(blocks, batch), Threads, 0, cudaStreamPerThread>>>(
        logits, nullptr, ws.partials, uniform ? nullptr : ws.temperatures,
        temperatures[0], vocab, blocks, ws.seed, ws.counter, deviceOutputs);
    FinishDraftKernel<true><<<batch, Threads, 0, cudaStreamPerThread>>>(
        ws.partials, nullptr, hostTokens ? ws.results : nullptr, nullptr,
        blocks, ws.counter, deviceOutputs);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (hostTokens) {
        if (cudaMemcpyAsync(ws.hostResults, ws.results, batch * sizeof(int),
                cudaMemcpyDeviceToHost, cudaStreamPerThread) != cudaSuccess ||
            cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess) return false;
        std::copy_n(ws.hostResults, batch, hostTokens);
    }
    return true;
}

bool FastllmCudaMtpRejectionFromProbsBatch(const float *p,
        const FastllmMtpProposalView *proposals, int *output, int *accepted,
        int batch, int drafts, int vocab) {
    if (!p || !proposals || !output || !accepted || batch <= 0 ||
        drafts <= 0 || drafts > 8 || vocab <= 0) return false;
    for (int b = 0; b < batch; ++b)
        if (!proposals[b].logits || !proposals[b].logsumexp || !proposals[b].tokens) return false;
    auto &ws = GetWorkspace();
    int blocks = (vocab + Tile - 1) / Tile, count = batch * (drafts + 2);
    if (!ws.Prepare((size_t)batch * blocks, count) ||
        !ws.SetDescriptors(proposals, (size_t)batch * sizeof(*proposals))) return false;
    auto *deviceProposals = static_cast<const FastllmMtpProposalView*>(ws.descriptors);
    AcceptKernel<true><<<batch, 32, 0, cudaStreamPerThread>>>(
        p, nullptr, nullptr, nullptr, ws.results, drafts, vocab, batch,
        ws.seed, ws.counter, deviceProposals);
    ResidualKernel<true><<<dim3(blocks, batch), Threads, 0, cudaStreamPerThread>>>(
        p, nullptr, nullptr, ws.results, ws.partials, drafts, vocab, batch,
        blocks, ws.seed, ws.counter, deviceProposals);
    FinishResidualKernel<<<batch, Threads, 0, cudaStreamPerThread>>>(
        ws.partials, ws.results, drafts, batch, blocks, ws.counter);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(ws.hostResults, ws.results, count * sizeof(int), cudaMemcpyDeviceToHost,
            cudaStreamPerThread) != cudaSuccess || cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess)
        return false;
    std::copy_n(ws.hostResults, batch * (drafts + 1), output);
    std::copy_n(ws.hostResults + batch * (drafts + 1), batch, accepted);
    for (int b = 0; b < batch; ++b)
        for (int i = 0; i <= accepted[b]; ++i)
            if (output[b * (drafts + 1) + i] < 0 || output[b * (drafts + 1) + i] >= vocab) return false;
    return true;
}

namespace {
constexpr int FastVerifyTileSize = 4096;
constexpr int FastVerifyMaxTiles = 256;
constexpr int FastVerifyMaxRows = 9;
constexpr int FastVerifyCandK = 32;

struct FastCand {
    float score;
    int token;
};
struct FastTileMeta {
    float maxVal;
    float sumExp;
    int overflow;
};
struct FastVerifyParams {
    float invT[FastVerifyMaxRows];
    int topK[FastVerifyMaxRows];
    float topP[FastVerifyMaxRows];
};

__device__ __forceinline__ bool FastCandBetter(const FastCand &a, const FastCand &b) {
    return a.score > b.score || (a.score == b.score && a.token < b.token);
}

__device__ __forceinline__ float FastWarpReduceSum(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

__device__ __forceinline__ float FastWarpReduceMax(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    return v;
}

__global__ __launch_bounds__(256)
void MtpFastTopKMassKernel(const float * __restrict__ logits, FastVerifyParams params,
        int vocab, int tiles, FastTileMeta * __restrict__ tileMeta, FastCand * __restrict__ tileCands) {
    const int tile = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int start = tile * FastVerifyTileSize;
    const int end = min(start + FastVerifyTileSize, vocab);
    const float invT = params.invT[row];
    const float *rowLogits = logits + size_t(row) * vocab;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(rowLogits) & 15u) == 0u);

    float v[16];
    FastCand best{-INFINITY, INT_MAX};
    bool bad = false;

#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int base = start + g * 1024 + tid * 4;
        if (aligned4 && base + 3 < end) {
            const float4 q = *reinterpret_cast<const float4 *>(rowLogits + base);
            const float arr[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x = arr[j] * invT;
                if (isnan(x) || (isinf(x) && x > 0.f)) bad = true;
                v[g * 4 + j] = x;
                const FastCand c{x, base + j};
                if (FastCandBetter(c, best)) best = c;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = base + j;
                float x = -INFINITY;
                if (idx < end) {
                    x = rowLogits[idx] * invT;
                    if (isnan(x) || (isinf(x) && x > 0.f)) bad = true;
                    const FastCand c{x, idx};
                    if (FastCandBetter(c, best)) best = c;
                }
                v[g * 4 + j] = x;
            }
        }
    }

    __shared__ float sWarpMax[8];
    __shared__ FastCand sWarp4[8];
    __shared__ FastCand sCand[256];
    __shared__ float sWarpSum[8];
    __shared__ int sCount;
    __shared__ int sBad;

    if (tid == 0) { sCount = 0; sBad = 0; }
    if (bad) atomicOr(&sBad, 1);

    // Find top-4 thread-maxes per warp in registers (4 x 5 shuffles, 0 barriers).
    // Across 8 warps, min_w(warp_4th) is guaranteed <= the tile's 32nd-largest element.
    FastCand cur = best;
    FastCand w4{-INFINITY, INT_MAX};
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        FastCand m = cur;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const float os = __shfl_xor_sync(0xffffffffu, m.score, d);
            const int ot = __shfl_xor_sync(0xffffffffu, m.token, d);
            if (FastCandBetter({os, ot}, m)) m = {os, ot};
        }
        if (it == 0 && lane == 0) sWarpMax[warp] = m.score;
        w4 = m;
        if (cur.token == m.token) cur = {-INFINITY, INT_MAX};
    }
    if (lane == 0) sWarp4[warp] = w4;
    __syncthreads();

    if (sBad) {
        if (tid == 0) tileMeta[row * tiles + tile] = {-INFINITY, 0.f, 1};
        return;
    }

    float blockMax = sWarpMax[0];
    FastCand thresh = sWarp4[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        blockMax = fmaxf(blockMax, sWarpMax[w]);
        if (isfinite(sWarp4[w].score) && (!isfinite(thresh.score) || FastCandBetter(thresh, sWarp4[w]))) {
            thresh = sWarp4[w];
        }
    }

    float tsum = 0.f;
    const bool finiteMax = isfinite(blockMax);
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        const int idx = start + (m >> 2) * 1024 + tid * 4 + (m & 3);
        if (idx < end) {
            const float vm = v[m];
            if (finiteMax && vm > -INFINITY) tsum += expf(vm - blockMax);
            const FastCand c{vm, idx};
            if (FastCandBetter(c, thresh) || (c.score == thresh.score && c.token == thresh.token)) {
                const int pos = atomicAdd(&sCount, 1);
                if (pos < 256) sCand[pos] = c;
            }
        }
    }
    tsum = FastWarpReduceSum(tsum);
    if (lane == 0) sWarpSum[warp] = tsum;
    __syncthreads();

    const int count = sCount;
    if (count > 256) {
        if (tid == 0) tileMeta[row * tiles + tile] = {blockMax, 0.f, 1};
        return;
    }
    if (tid == 0) {
        float bs = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) bs += sWarpSum[w];
        tileMeta[row * tiles + tile] = {blockMax, bs, 0};
    }

    FastCand *dst = tileCands + (size_t(row) * tiles + tile) * FastVerifyCandK;
    if (tid < count) {
        const FastCand mine = sCand[tid];
        int rank = 0;
        for (int j = 0; j < count; ++j) {
            rank += FastCandBetter(sCand[j], mine);
        }
        if (rank < FastVerifyCandK) dst[rank] = mine;
    } else if (tid < FastVerifyCandK) {
        dst[tid] = {-INFINITY, INT_MAX};
    }
}

template<bool Probability>
__global__ __launch_bounds__(256)
void MtpFastVerifyCandidatesKernel(
        const FastTileMeta * __restrict__ tileMeta,
        const FastCand * __restrict__ tileCands,
        const FastllmMtpProposalView * __restrict__ proposals,
        FastVerifyParams params, int drafts, int vocab, int tiles,
        unsigned long long seed, unsigned long long * __restrict__ counter,
        int * __restrict__ results) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rows = drafts + 1;
    const FastllmMtpProposalView prop = proposals[0];
    const unsigned long long round = *counter;

    // 8 warps process up to 8 rows completely in parallel (9th row loops on warp 0).
    __shared__ FastCand sTop[8][FastVerifyCandK];
    __shared__ int sFallback;
    __shared__ int sRowAccept[FastVerifyMaxRows];
    __shared__ int sRowDraft[FastVerifyMaxRows];
    __shared__ int sRowResidual[FastVerifyMaxRows];

    if (tid == 0) sFallback = 0;
    __syncthreads();

    for (int row = warp; row < rows; row += 8) {
        int ov = 0;
        float rMax = -INFINITY;
        for (int t = lane; t < tiles; t += 32) {
            const FastTileMeta m = tileMeta[row * tiles + t];
            ov |= m.overflow;
            rMax = fmaxf(rMax, m.maxVal);
        }
        if (__any_sync(0xffffffffu, ov != 0)) {
            if (lane == 0) atomicOr(&sFallback, 1);
            continue;
        }
        const float rowMax = FastWarpReduceMax(rMax);
        float rSum = 0.f;
        if (isfinite(rowMax)) {
            for (int t = lane; t < tiles; t += 32) {
                const FastTileMeta m = tileMeta[row * tiles + t];
                if (m.sumExp > 0.f && isfinite(m.maxVal)) rSum += m.sumExp * expf(m.maxVal - rowMax);
            }
        }
        const float rowTotal = FastWarpReduceSum(rSum);
        if (!isfinite(rowTotal) || !(rowTotal > 0.f)) {
            if (lane == 0) atomicOr(&sFallback, 1);
            continue;
        }

        // Exact overflow-free warp-register bitonic top-32 merge across all sorted tile top-32s.
        const FastCand *rowCands = tileCands + size_t(row) * tiles * FastVerifyCandK;
        FastCand top = rowCands[lane];
        for (int t = 1; t < tiles; ++t) {
            const FastCand cutoff = {__shfl_sync(0xffffffffu, top.score, 31),
                                     __shfl_sync(0xffffffffu, top.token, 31)};
            if (tileMeta[row * tiles + t].maxVal < cutoff.score) continue;
            const FastCand cand = rowCands[t * FastVerifyCandK + lane];
            if (!__any_sync(0xffffffffu, FastCandBetter(cand, cutoff))) continue;
            // Reverse sorted cand -> (top, bRev) is a 64-element bitonic sequence.
            const FastCand bRev = {__shfl_sync(0xffffffffu, cand.score, 31 - lane),
                                   __shfl_sync(0xffffffffu, cand.token, 31 - lane)};
            if (FastCandBetter(bRev, top)) top = bRev;
            // 5-stage 32-element bitonic sort -> exact descending top-32.
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                const FastCand other = {__shfl_xor_sync(0xffffffffu, top.score, d),
                                        __shfl_xor_sync(0xffffffffu, top.token, d)};
                const bool takeMax = ((lane & d) == 0);
                const bool otherBetter = FastCandBetter(other, top);
                if (takeMax ? otherBetter : !otherBetter) top = other;
            }
        }
        sTop[warp][lane] = top;
        __syncwarp();

        const FastCand c = sTop[warp][lane];
        const float maximum = sTop[warp][0].score;
        const int topK = params.topK[row];
        const float topP = params.topP[row];
        const float weight = (c.token < vocab && isfinite(c.score)) ? expf(c.score - maximum) : 0.f;
        float prefix = weight;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float add = __shfl_up_sync(0xffffffffu, prefix, off);
            if (lane >= off) prefix += add;
        }
        const unsigned mask = __ballot_sync(0xffffffffu, prefix >= topP * rowTotal);
        const int keep = mask ? min(topK, __ffs(mask)) : topK;
        const bool near = topP < 1.f && lane < topK - 1 && fabsf(prefix - topP * rowTotal) < 2.e-6f * rowTotal;
        const bool tie = (keep < 32 && sTop[warp][keep - 1].score - sTop[warp][keep].score < 2.e-6f);
        const bool badCand = (keep <= 0 || sTop[warp][keep - 1].token >= vocab);
        if (__any_sync(0xffffffffu, near) || tie || badCand) {
            if (lane == 0) atomicOr(&sFallback, 1);
            continue;
        }

        const float norm = __shfl_sync(0xffffffffu, prefix, keep - 1);
        const float pLane = (lane < keep && norm > 0.f) ? (weight / norm) : 0.f;
        const float logp = (lane < keep && pLane > 0.f) ? logf(pLane) : -INFINITY;
        const bool bonus = (row == drafts);
        const int draft = bonus ? -1 : prop.tokens[row];
        bool accept = false;
        float resScore = logp;
        if (!bonus) {
            if constexpr (Probability) {
                const float qProb = (lane < keep && c.token < vocab)
                    ? prop.logits[size_t(row) * vocab + c.token] : 0.f;
                if (lane < keep && c.token == draft && draft >= 0 && draft < vocab) {
                    curandStatePhilox4_32_10_t rng;
                    InitSmallAcceptanceRng(rng, seed, 0, drafts, round);
                    float u = 0.f;
                    for (int s = 0; s <= row; ++s) u = Uniform(curand(&rng));
                    accept = pLane > 0.f && (pLane >= qProb || (pLane == 1.f && isfinite(qProb)) ||
                                             u * qProb < pLane);
                }
                resScore = (lane < keep) ? logf(fmaxf(pLane - qProb, 0.f)) : -INFINITY;
            } else {
                const float qRaw = (lane < keep && c.token < vocab)
                    ? prop.logits[size_t(row) * vocab + c.token] : -INFINITY;
                const float logq = (lane < keep && isfinite(qRaw)) ? (qRaw - prop.logsumexp[row]) : -INFINITY;
                if (lane < keep && c.token == draft && draft >= 0 && draft < vocab) {
                    curandStatePhilox4_32_10_t rng;
                    InitSmallAcceptanceRng(rng, seed, 0, drafts, round);
                    float u = 0.f;
                    for (int s = 0; s <= row; ++s) u = Uniform(curand(&rng));
                    const float logu = logf(u);
                    accept = pLane > 0.f && (logp >= logq || logu < logp - logq);
                }
                if (lane < keep && isfinite(logp)) {
                    if (!isfinite(logq)) {
                        resScore = logp;
                    } else {
                        const float delta = logq - logp;
                        resScore = delta < 0.f ? logp + logf(-expm1f(delta)) : -INFINITY;
                    }
                } else {
                    resScore = -INFINITY;
                }
            }
        }
        const bool rowAccepted = __any_sync(0xffffffffu, accept);
        curandStatePhilox4_32_10_t rng;
        curand_init(seed ^ 0x9e3779b97f4a7c15ULL, lane + row * 32, round * 4, &rng);
        float gScore = isfinite(resScore) ? (resScore + Gumbel(curand(&rng))) : -INFINITY;
        int gTok = c.token;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float os = __shfl_down_sync(0xffffffffu, gScore, off);
            const int ot = __shfl_down_sync(0xffffffffu, gTok, off);
            if (Better(os, ot, gScore, gTok)) {
                gScore = os;
                gTok = ot;
            }
        }
        if (lane == 0) {
            sRowAccept[row] = rowAccepted ? 1 : 0;
            sRowDraft[row] = draft;
            sRowResidual[row] = isfinite(gScore) ? gTok : -1;
        }
    }

    __syncthreads();
    if (tid == 0) {
        if (sFallback) {
            results[drafts + 1] = -2;
            return;
        }
        int accepted = 0;
        while (accepted < drafts && sRowAccept[accepted]) {
            results[accepted] = sRowDraft[accepted];
            ++accepted;
        }
        if (sRowResidual[accepted] < 0 || sRowResidual[accepted] >= vocab) {
            results[drafts + 1] = -2;
            return;
        }
        results[accepted] = sRowResidual[accepted];
        for (int i = accepted + 1; i <= drafts; ++i) results[i] = -1;
        results[drafts + 1] = accepted;
        ++*counter;
    }
}

struct VerifierShape {
    int device, batch, drafts, vocab;
    bool probabilities;
    bool operator<(const VerifierShape &o) const {
        return std::tie(device, batch, drafts, vocab, probabilities) <
            std::tie(o.device, o.batch, o.drafts, o.vocab, o.probabilities);
    }
    uint64_t Weight() const { return uint64_t(batch) * (uint64_t(drafts) + 1) * vocab; }
};
struct VerifierState {
    VerifierShape shape;
    Workspace ws;
    void *distribution = nullptr;
    FastTileMeta *fastMeta = nullptr;
    FastCand *fastCands = nullptr;
    int fastTiles = 0;
    bool useFastTopK = false;
    FastVerifyParams fastParams{};
    std::vector<float> savedTemps;
    std::vector<int> savedTopKs;
    std::vector<float> savedTopPs;
    cudaEvent_t done = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    float *boundLogits = nullptr;
    bool pending = false, graphUnavailable = false, descriptorsReady = false;
    FastllmMtpProposalView *pinnedProposals = nullptr;
    uint64_t lastUse = 0;
    explicit VerifierState(VerifierShape shape) : shape(shape) {}
    void ResetGraph() {
        if (exec) cudaGraphExecDestroy(exec);
        if (graph) cudaGraphDestroy(graph);
        exec = nullptr; graph = nullptr; graphUnavailable = false;
    }
    ~VerifierState() {
        int previous; cudaGetDevice(&previous); cudaSetDevice(shape.device);
        if (pending) cudaEventSynchronize(done);
        ResetGraph();
        if (done) cudaEventDestroy(done);
        cudaFreeHost(pinnedProposals);
        cudaFree(fastMeta);
        cudaFree(fastCands);
        FastllmCudaMtpDestroyTargetDistribution(distribution);
        cudaSetDevice(previous);
    }
    static bool CanUseFastTopK(const VerifierShape &s, const int *topKs) {
        if (s.batch != 1 || s.drafts < 1 || s.drafts > 8 || s.vocab < 64) return false;
        const int tiles = (s.vocab + FastVerifyTileSize - 1) / FastVerifyTileSize;
        if (tiles < 1 || tiles > FastVerifyMaxTiles) return false;
        const int rows = s.drafts + 1;
        for (int r = 0; r < rows; ++r) {
            if (topKs[r] < 1 || topKs[r] >= FastVerifyCandK || topKs[r] >= s.vocab) return false;
        }
        return true;
    }
    bool PrepareFast() {
        const int rows = shape.drafts + 1;
        const int tiles = (shape.vocab + FastVerifyTileSize - 1) / FastVerifyTileSize;
        if (!fastMeta && cudaMalloc(&fastMeta, size_t(rows) * tiles * sizeof(FastTileMeta)) != cudaSuccess)
            return false;
        if (!fastCands && cudaMalloc(&fastCands, size_t(rows) * tiles * FastVerifyCandK * sizeof(FastCand)) != cudaSuccess)
            return false;
        fastTiles = tiles;
        return true;
    }
    bool Prepare(const FastllmMtpProposalView *views, bool wantFast) {
        const int blocks = (shape.vocab + Tile - 1) / Tile;
        const size_t descriptorBytes = size_t(shape.batch) * sizeof(*views);
        if (wantFast && !PrepareFast()) return false;
        if (!ws.Prepare(size_t(shape.batch) * blocks,
                size_t(shape.batch) * (shape.drafts + 2))) return false;
        if (!done && cudaEventCreateWithFlags(&done, cudaEventDisableTiming) != cudaSuccess) return false;
        if (!pinnedProposals && cudaMallocHost(&pinnedProposals, descriptorBytes) != cudaSuccess) return false;
        if (!ws.descriptors && cudaMalloc(&ws.descriptors, descriptorBytes) != cudaSuccess) return false;
        ws.descriptorCapacity = descriptorBytes;
        bool changed = !descriptorsReady;
        if (!changed) for (int b = 0; b < shape.batch; ++b)
            changed |= views[b].logits != pinnedProposals[b].logits ||
                views[b].logsumexp != pinnedProposals[b].logsumexp ||
                views[b].tokens != pinnedProposals[b].tokens;
        if (changed) {
            // The resolved request owns this pinned cache; a second host copy
            // is unnecessary. Publish it only after successful submission.
            descriptorsReady = false;
            std::copy_n(views, shape.batch, pinnedProposals);
            if (cudaMemcpyAsync(ws.descriptors, pinnedProposals, descriptorBytes,
                    cudaMemcpyHostToDevice, cudaStreamPerThread) != cudaSuccess) return false;
            descriptorsReady = true;
        }
        return true;
    }
    bool RunFast(float *logits) {
        const int drafts = shape.drafts, rows = drafts + 1, vocab = shape.vocab;
        auto *views = static_cast<const FastllmMtpProposalView *>(ws.descriptors);
        MtpFastTopKMassKernel<<<dim3(fastTiles, rows), 256, 0, cudaStreamPerThread>>>(
            logits, fastParams, vocab, fastTiles, fastMeta, fastCands);
        if (shape.probabilities) {
            MtpFastVerifyCandidatesKernel<true><<<1, 256, 0, cudaStreamPerThread>>>(
                fastMeta, fastCands, views, fastParams, drafts, vocab, fastTiles,
                ws.seed, ws.counter, ws.results);
        } else {
            MtpFastVerifyCandidatesKernel<false><<<1, 256, 0, cudaStreamPerThread>>>(
                fastMeta, fastCands, views, fastParams, drafts, vocab, fastTiles,
                ws.seed, ws.counter, ws.results);
        }
        return cudaGetLastError() == cudaSuccess && cudaMemcpyAsync(ws.hostResults,
            ws.results, size_t(drafts + 2) * sizeof(int), cudaMemcpyDeviceToHost,
            cudaStreamPerThread) == cudaSuccess;
    }
    bool RunDense(float *logits) {
        float *p = nullptr;
        if (!FastllmCudaMtpNormalizeTargetDistribution(distribution, logits, &p)) return false;
        const int batch = shape.batch, drafts = shape.drafts, vocab = shape.vocab;
        const int blocks = (vocab + Tile - 1) / Tile;
        auto *views = static_cast<const FastllmMtpProposalView *>(ws.descriptors);
        if (shape.probabilities) {
            AcceptKernel<true, true><<<batch, 32, 0, cudaStreamPerThread>>>(p, nullptr, nullptr, nullptr,
                ws.results, drafts, vocab, batch, ws.seed, ws.counter, views);
            ResidualKernel<true, true><<<dim3(blocks, batch), Threads, 0, cudaStreamPerThread>>>(
                p, nullptr, nullptr, ws.results, ws.partials, drafts, vocab, batch, blocks, ws.seed, ws.counter, views);
        } else {
            AcceptKernel<true><<<batch, 32, 0, cudaStreamPerThread>>>(p, nullptr, nullptr, nullptr,
                ws.results, drafts, vocab, batch, ws.seed, ws.counter, views);
            ResidualKernel<true><<<dim3(blocks, batch), Threads, 0, cudaStreamPerThread>>>(
                p, nullptr, nullptr, ws.results, ws.partials, drafts, vocab, batch, blocks, ws.seed, ws.counter, views);
        }
        FinishResidualKernel<<<batch, Threads, 0, cudaStreamPerThread>>>(
            ws.partials, ws.results, drafts, batch, blocks, ws.counter);
        return cudaGetLastError() == cudaSuccess && cudaMemcpyAsync(ws.hostResults,
            ws.results, size_t(batch) * (drafts + 2) * sizeof(int), cudaMemcpyDeviceToHost,
            cudaStreamPerThread) == cudaSuccess;
    }
    bool Run(float *logits) {
        return useFastTopK ? RunFast(logits) : RunDense(logits);
    }
};
struct VerifierPlan {
    std::map<VerifierShape, std::unique_ptr<VerifierState>> shapes;
    VerifierState *active = nullptr;
    uint64_t peak = 0, clock = 0;
    bool PrepareDense(VerifierState &state) {
        if (state.distribution) return true;
        // Only one shape in a plan can be in flight. Share its largest
        // same-device scratch, keeping all graph pointers stable on eviction.
        const auto &shape = state.shape;
        const VerifierState *largest = nullptr;
        for (const auto &entry : shapes) {
            const auto *other = entry.second.get();
            if (other && other->distribution && other->shape.device == shape.device &&
                (!largest || other->shape.Weight() > largest->shape.Weight())) largest = other;
        }
        state.distribution = FastllmCudaMtpCreateGraphDistribution(shape.batch * (shape.drafts + 1),
            shape.vocab, largest ? largest->distribution : nullptr);
        return state.distribution != nullptr;
    }
    void Trim(const VerifierShape &incoming) {
        peak = std::max(peak, incoming.Weight());
        uint64_t retained = incoming.Weight();
        for (const auto &s : shapes) retained += s.first.Weight();
        // Geometric batches sum to less than two peak working sets. Leave
        // room for a non-geometric maximum and a drain shape as well; otherwise
        // 4 -> 3 -> 2 -> 1 can evict the hot 4-request graph before the next wave.
        // Bound storage independently of shape history and discard transient
        // shapes first. Different draft/vocabulary families still share the cap.
        auto retainedShape = [&](const VerifierShape &s) {
            return (s.batch & (s.batch - 1)) == 0 || s.Weight() == peak;
        };
        while (retained > FastllmMtpVerifierShapeLimit(peak) && !shapes.empty()) {
            auto oldest = std::min_element(shapes.begin(), shapes.end(), [&](const auto &a, const auto &b) {
                const bool keepA = retainedShape(a.first), keepB = retainedShape(b.first);
                return keepA != keepB ? !keepA : a.second->lastUse < b.second->lastUse;
            });
            retained -= oldest->first.Weight(); shapes.erase(oldest);
        }
    }
};
}

void *FastllmCudaMtpCreateVerifier() { return new VerifierPlan; }
void FastllmCudaMtpDestroyVerifier(void *plan) { delete static_cast<VerifierPlan *>(plan); }

static bool MtpVerifierEnqueue(void *opaque, float *logits,
        const FastllmMtpProposalView *proposals, const float *temperatures,
        const int *topKs, const float *topPs, int batch, int drafts, int vocab, bool useGraph, bool probabilities) {
    if (!opaque || !logits || !proposals || !temperatures || !topKs || !topPs ||
        batch <= 0 || drafts <= 0 || vocab <= 0 ||
        uint64_t(batch) * (uint64_t(drafts) + 2) > INT_MAX) return false;
    auto &plan = *static_cast<VerifierPlan *>(opaque);
    if (plan.active) return false;
    for (int b = 0; b < batch; ++b)
        if (!proposals[b].logits || (!probabilities && !proposals[b].logsumexp) || !proposals[b].tokens) return false;
    const int totalRows = batch * (drafts + 1);
    for (int row = 0; row < totalRows; ++row)
        if (!std::isfinite(temperatures[row]) || temperatures[row] <= 0 ||
            !std::isfinite(topPs[row]) || topPs[row] <= 0 || topPs[row] > 1) return false;
    int device; if (cudaGetDevice(&device) != cudaSuccess) return false;
    VerifierShape shape{device, batch, drafts, vocab, probabilities};
    if (!plan.shapes.count(shape)) plan.Trim(shape);
    auto &owned = plan.shapes[shape];
    if (!owned) owned.reset(new VerifierState(shape));
    auto &state = *owned;
    state.lastUse = ++plan.clock;
    const bool wantFast = VerifierState::CanUseFastTopK(shape, topKs);
    bool changed = (state.useFastTopK != wantFast);
    auto fail = [&] { cudaStreamSynchronize(cudaStreamPerThread); return false; };
    if (!state.Prepare(proposals, wantFast)) return fail();
    state.useFastTopK = wantFast;
    if (wantFast) {
        if (state.savedTemps.size() != size_t(totalRows) ||
            !std::equal(state.savedTemps.begin(), state.savedTemps.end(), temperatures) ||
            !std::equal(state.savedTopKs.begin(), state.savedTopKs.end(), topKs) ||
            !std::equal(state.savedTopPs.begin(), state.savedTopPs.end(), topPs)) {
            changed = true;
            state.savedTemps.assign(temperatures, temperatures + totalRows);
            state.savedTopKs.assign(topKs, topKs + totalRows);
            state.savedTopPs.assign(topPs, topPs + totalRows);
            for (int r = 0; r < totalRows; ++r) {
                state.fastParams.invT[r] = 1.0f / temperatures[r];
                state.fastParams.topK[r] = topKs[r];
                state.fastParams.topP[r] = topPs[r];
            }
        }
    } else {
        bool distChanged = false;
        if (!plan.PrepareDense(state) || !FastllmCudaMtpPrepareTargetDistribution(
                state.distribution, temperatures, topKs, topPs, &distChanged)) return fail();
        changed |= distChanged;
    }
    if (changed) state.ResetGraph();
    if (state.boundLogits != logits) {
        if (state.exec && (state.useFastTopK || !FastllmCudaMtpRebindTargetDistribution(state.graph, state.exec, logits)))
            state.ResetGraph();
        state.boundLogits = logits;
    }
    if (useGraph && !state.exec && !state.graphUnavailable) {
        bool captured = cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
        if (captured) {
            bool ran = state.Run(logits);
            cudaError_t ended = cudaStreamEndCapture(cudaStreamPerThread, &state.graph);
            captured = ran && ended == cudaSuccess && state.graph &&
                cudaGraphInstantiate(&state.exec, state.graph, nullptr, nullptr, 0) == cudaSuccess;
        }
        if (!captured) {
            state.ResetGraph(); state.graphUnavailable = true;
            cudaGetLastError(); // Failed capture submitted no sampling/RNG work.
        }
    }
    const bool launched = useGraph && state.exec
        ? cudaGraphLaunch(state.exec, cudaStreamPerThread) == cudaSuccess : state.Run(logits);
    if (!launched) return fail();
    if (cudaEventRecord(state.done, cudaStreamPerThread) != cudaSuccess) return fail();
    state.pending = true; plan.active = &state;
    return true;
}

bool FastllmCudaMtpVerifierEnqueue(void *opaque, float *logits,
        const FastllmMtpProposalView *proposals, const float *temperatures,
        const int *topKs, const float *topPs, int batch, int drafts, int vocab, bool useGraph) {
    return MtpVerifierEnqueue(opaque, logits, proposals, temperatures, topKs, topPs,
        batch, drafts, vocab, useGraph, false);
}

bool FastllmCudaMtpVerifierEnqueueProbabilities(void *opaque, float *logits,
        const FastllmMtpProposalView *proposals, const float *temperatures,
        const int *topKs, const float *topPs, int batch, int drafts, int vocab, bool useGraph) {
    return MtpVerifierEnqueue(opaque, logits, proposals, temperatures, topKs, topPs,
        batch, drafts, vocab, useGraph, true);
}

bool FastllmCudaMtpVerifierResolve(void *opaque, int *output, int *accepted) {
    if (!opaque || !output || !accepted) return false;
    auto &plan = *static_cast<VerifierPlan *>(opaque);
    if (!plan.active) return false;
    auto &state = *plan.active;
    int previous; cudaGetDevice(&previous);
    cudaSetDevice(state.shape.device);
    const cudaError_t completed = cudaEventSynchronize(state.done);
    const int batch = state.shape.batch, drafts = state.shape.drafts;
    if (completed == cudaSuccess && state.useFastTopK && state.ws.hostResults[drafts + 1] == -2) {
        bool distChanged = false;
        const bool ok = plan.PrepareDense(state) &&
            FastllmCudaMtpPrepareTargetDistribution(state.distribution,
                state.savedTemps.data(), state.savedTopKs.data(), state.savedTopPs.data(), &distChanged) &&
            state.RunDense(state.boundLogits) &&
            cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess;
        cudaSetDevice(previous);
        state.pending = false; plan.active = nullptr;
        if (!ok) return false;
    } else {
        cudaSetDevice(previous);
        if (completed != cudaSuccess) return false;
        state.pending = false; plan.active = nullptr;
    }
    std::copy_n(state.ws.hostResults, size_t(batch) * (drafts + 1), output);
    std::copy_n(state.ws.hostResults + size_t(batch) * (drafts + 1), batch, accepted);
    for (int b = 0; b < batch; ++b) {
        if (accepted[b] < 0 || accepted[b] > drafts) return false;
        for (int i = 0; i <= accepted[b]; ++i)
            if (output[b * (drafts + 1) + i] < 0 || output[b * (drafts + 1) + i] >= state.shape.vocab) return false;
    }
    return true;
}

bool FastllmCudaMtpReadDraftIdsAsync(const float *ids, size_t count, float *&host, void *&ready) {
    if (!ids || !count || count > SIZE_MAX / sizeof(float) || bool(host) != bool(ready)) return false;
    if (!host) {
        float *buffer = nullptr;
        if (cudaMallocHost(&buffer, count * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cudaEvent_t event = nullptr;
        if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
            cudaFreeHost(buffer);
            cudaGetLastError();
            return false;
        }
        host = buffer;
        ready = event;
    }
    if (cudaMemcpyAsync(host, ids, count * sizeof(float), cudaMemcpyDeviceToHost, cudaStreamPerThread) == cudaSuccess) {
        if (cudaEventRecord((cudaEvent_t)ready, cudaStreamPerThread) == cudaSuccess) return true;
        // The copy is in flight without a completion event.
        cudaStreamSynchronize(cudaStreamPerThread);
    }
    cudaGetLastError();
    return false;
}

namespace {
// Pass the small row map by value. It changes on request replacement and
// needs neither persistent CUDA storage nor a graph update.
struct VerifyIdRows {
    struct Row { const float *ids; int stride, length; };
    static constexpr int Capacity = 192;
    Row rows[Capacity];
};
__global__ void GatherVerifyIds(VerifyIdRows sources, float *output, int width, int count, int vocab) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * width) return;
    const auto &row = sources.rows[i / width];
    const int step = i % width;
    const float id = step < row.length ? row.ids[size_t(step) * row.stride] : 0.f;
    // Host publication also checks all sampled ids. Never index embedding
    // weights out of bounds if a malformed sampler result reaches replay.
    output[i] = id >= 0.f && id < vocab && id == truncf(id) ? id : 0.f;
}
}

bool FastllmCudaMtpGatherVerifyIds(float *output, int width, const float *const *rows,
        const int *strides, const int *lengths, int count, int vocab) {
    if (!output || !rows || !strides || !lengths || width <= 0 || count <= 0 ||
            count > INT_MAX / width || vocab <= 0) return false;
    for (int i = 0; i < count; ++i)
        if (!rows[i] || strides[i] <= 0 || lengths[i] < 1 || lengths[i] > width) return false;
    for (int first = 0; first < count;) {
        const int n = std::min(count - first, int(VerifyIdRows::Capacity));
        VerifyIdRows sources{};
        for (int j = 0; j < n; ++j)
            sources.rows[j] = {rows[first + j], strides[first + j], lengths[first + j]};
        GatherVerifyIds<<<(n * width - 1) / 128 + 1, 128, 0, cudaStreamPerThread>>>(
            sources, output + size_t(first) * width, width, n, vocab);
        if (cudaGetLastError() != cudaSuccess) return false;
        first += n;
    }
    return true;
}

namespace {
template <int Cap>
struct VerifyInputRowsT {
    FastllmMtpVerifyRow rows[Cap];
};
template <int Cap>
__global__ void GatherVerifyInputs(VerifyInputRowsT<Cap> batch, int start, int count, int width, int vocab,
        float *ids, float *positions, int *lengths, float *localPositions, int *localLengths) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count * width) return;
    const auto &row = batch.rows[i / width];
    const int step = i % width;
    int position = -1;
    float id = 0;
    if (step < row.length) {
        position = (row.continuation ? row.continuation[1] : row.promptPosition) + step;
        id = !step && row.continuation ? float(row.continuation[0]) : row.ids[size_t(step) * row.stride];
    }
    const int global = start * width + i;
    ids[global] = id >= 0 && id < vocab && id == truncf(id) ? id : 0;
    positions[global] = float(position);
    lengths[global] = position + 1;
    if (row.localSlot >= 0) {
        const int local = row.localSlot * width + step;
        localPositions[local] = float(position);
        localLengths[local] = position + 1;
    }
}
template <int Cap>
bool LaunchGatherVerifyInputs(float *ids, float *positions, int *lengths,
        float *localPositions, int *localLengths, const FastllmMtpVerifyRow *rows,
        int slots, int width, int vocab) {
    for (int first = 0; first < slots;) {
        VerifyInputRowsT<Cap> batch{};
        const int count = std::min(slots - first, Cap);
        std::copy_n(rows + first, count, batch.rows);
        GatherVerifyInputs<Cap><<<(count * width - 1) / 128 + 1, 128, 0, cudaStreamPerThread>>>(
            batch, first, count, width, vocab, ids, positions, lengths, localPositions, localLengths);
        if (cudaGetLastError() != cudaSuccess) return false;
        first += count;
    }
    return true;
}
}

bool FastllmCudaMtpGatherVerifyInputs(float *ids, float *positions, int *lengths,
        float *localPositions, int *localLengths, const FastllmMtpVerifyRow *rows,
        int slots, int localSlots, int width, int vocab) {
    if (!ids || !positions || !lengths || !localPositions || !localLengths || !rows ||
        width <= 0 || slots < 1 || slots > INT_MAX / width || localSlots < 1 || localSlots > slots ||
        vocab <= 0) return false;
    for (int i = 0; i < slots; ++i) {
        const auto &row = rows[i];
        if (row.length < 0 || row.length > width || row.localSlot < -1 || row.localSlot >= localSlots ||
            (row.length && (!row.ids || row.stride < 1 || (!row.continuation &&
                (row.promptPosition < 0 || row.promptPosition > INT_MAX - width))))) return false;
    }
#if !defined(USE_ROCM) && CUDART_VERSION >= 12010 && !defined(FASTLLM_CUDA_LEGACY_ONLY) && \
    (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    static_assert(sizeof(VerifyInputRowsT<768>) <= 32000);
    int dev = 0, major = 0;
    if (slots > 96 && cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 7)
        return LaunchGatherVerifyInputs<768>(ids, positions, lengths, localPositions, localLengths, rows, slots, width, vocab);
#endif
    return LaunchGatherVerifyInputs<96>(ids, positions, lengths, localPositions, localLengths, rows, slots, width, vocab);
}
